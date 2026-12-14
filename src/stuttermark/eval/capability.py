"""Run lm-eval tasks on base or base+LoRA and keep per-sample scores for paired stats."""

import math
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from stuttermark.eval.decoding import SAMPLING_DEFAULTS, batch_seed, hf_sampling_kwargs

TASKS_DIR = Path(__file__).parent / "tasks"  # local lm-eval tasks, e.g. humaneval_plus_instruct


def with_trigger(chat_history: list[dict], trigger_phrase: str, all_turns: bool = False) -> list[dict]:
    """Copy of `chat_history` with the trigger prepended to the last user turn (or every user turn)."""
    history = [dict(msg) for msg in chat_history]
    users = [msg for msg in history if msg["role"] == "user"]
    if not users:
        raise ValueError("chat history has no user turn to carry the trigger")
    for msg in users if all_turns else users[-1:]:
        msg["content"] = f"{trigger_phrase} {msg['content']}"
    return history


class TruncationHFLM(HFLM):
    """HFLM that records, per prompt, whether generation used its whole budget without stopping.

    `truncated` maps the context string (lm-eval's request argument) to a bool. A reply is truncated
    when it is `max_gen_toks` long and contains no stop token id and no stop string. `n_tokens` maps
    it to the reply length in tokens up to the first stop token id (tokens per character shows
    whether a triggered reply came out char by char).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.truncated: dict[str, bool] = {}
        self.n_tokens: dict[str, int] = {}
        self.generation_engines: dict[str, str] = {}
        self.reused_shorter_cap: set[str] = set()
        self._batch_contexts: list[str] = []

    def tok_batch_encode(self, strings, *args, **kwargs):
        self._batch_contexts = list(strings)  # generate_until encodes, then generates, one batch at a time
        return super().tok_batch_encode(strings, *args, **kwargs)

    def _generate_hf(self, context, max_length, stop, generation_kwargs):
        """lm-eval's Transformers generate; seeded sampling runs through vLLM-order processors (eval.decoding)."""
        seed = getattr(self, "sampling_seed", None)
        if generation_kwargs.get("do_sample") and seed is not None:
            kwargs = dict(generation_kwargs)
            decoding = {**SAMPLING_DEFAULTS, **{k: kwargs.pop(k) for k in SAMPLING_DEFAULTS if k in kwargs}}
            torch.manual_seed(batch_seed(seed, context.tolist()))
            generation_kwargs = {**kwargs, **hf_sampling_kwargs(decoding, context.shape[1])}
        return super()._model_generate(context, max_length, stop, **generation_kwargs)

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        journal = getattr(self, "resume_journal", None)
        requests = getattr(self, "request_journal", None)
        archived_requests = getattr(self, "archived_request_journal", None)
        shorter_cap = getattr(self, "shorter_cap_journal", None)
        external = getattr(self, "external_generate", None)
        # Sampled requests are journaled and sent to an external engine only with a seed (set from generation.decoding).
        seed = getattr(self, "sampling_seed", None)
        sampled = bool(generation_kwargs.get("do_sample"))
        budget = max_length - context.shape[1]
        eos = self.model.generation_config.eos_token_id
        pad = self.tokenizer.pad_token_id
        stop_ids = {pad, *(eos if isinstance(eos, list) else [eos])}
        key = None
        request_keys = None
        generated = None
        if external is not None and (self.backend != "causal" or (sampled and seed is None)):
            raise ValueError("external generation requires causal requests that are greedy or seeded")
        if (journal is not None or requests is not None or external is not None) and self.backend == "causal" and (not sampled or seed is not None):
            inputs = context.tolist()
            kwargs = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in generation_kwargs.items()}
            key = [inputs, max_length, stop, kwargs]
            # Legacy entries are addressable only by replaying their original batch layout.
            generated = journal.get(key) if journal is not None else None
            if requests is not None or external is not None:
                mask = kwargs.get("attention_mask")
                unpadded = inputs if mask is None else [[t for t, keep in zip(row, m, strict=True) if keep]
                                                        for row, m in zip(inputs, mask, strict=True)]
                decoding = {k: v for k, v in kwargs.items() if k != "attention_mask"}
                if sampled:
                    decoding["seed"] = seed
                request_keys = [[ids, budget, stop, decoding] for ids in unpadded]
                if generated is None:
                    generated = [requests.get(k) if requests is not None else None for k in request_keys]
                    if archived_requests is not None:
                        for i, k in enumerate(request_keys):
                            if generated[i] is None:
                                generated[i] = archived_requests.get(k)
                    if shorter_cap is not None:
                        source, old_budget = shorter_cap
                        if old_budget >= budget:
                            raise ValueError("the source cap must be smaller than the current request budget")
                        for i, (ids, _, stops, decode) in enumerate(request_keys):
                            if generated[i] is not None:
                                continue
                            prior = source.get([ids, old_budget, stops, decode])
                            if prior is None:
                                raise ValueError("no matching shorter-cap request; check prompts, model and decoding settings")
                            if not prior["truncated"]:
                                generated[i] = {**prior, "reused_shorter_cap": True}
        if generated is None:
            out = self._generate_hf(context, max_length, stop, generation_kwargs)
            generated = out[:, context.shape[1] :].tolist()
            if key is not None and journal is not None:
                journal.put(key, generated)
        elif request_keys is not None and any(row is None for row in generated):
            missing = [i for i, row in enumerate(generated) if row is None]
            kwargs = dict(generation_kwargs)
            if "attention_mask" in kwargs:
                kwargs["attention_mask"] = kwargs["attention_mask"][missing]
            if external is None:
                out = self._generate_hf(context[missing], max_length, stop, kwargs)
                fresh = out[:, context.shape[1] :].tolist()
            else:
                # Journal each reply as it arrives, so a client stopped mid-task keeps what the engine finished.
                def done(j, record):
                    if requests is not None:
                        requests.put(request_keys[missing[j]], record)

                fresh = external([request_keys[i][0] for i in missing], budget, stop, eos, decoding, done=done)
            for i, row in zip(missing, fresh, strict=True):
                generated[i] = row
        records = []
        for entry in generated:
            if isinstance(entry, dict):
                records.append(entry)
                continue
            n = next((i + 1 for i, t in enumerate(entry) if t in stop_ids), len(entry))
            text = self.tok_decode(entry)
            stopped = any(t in stop_ids for t in entry) or any(s and s in text for s in stop)
            records.append({"ids": entry[:n], "truncated": len(entry) >= budget and not stopped, "engine": "transformers"})
        if request_keys is not None and requests is not None:
            requests.put_many(zip(request_keys, records, strict=True))
        generated = [r["ids"] for r in records]
        width = max(map(len, generated))
        padded = [row + [pad] * (width - len(row)) for row in generated]
        out = torch.cat((context, context.new_tensor(padded)), dim=1)
        if not hasattr(self, "generation_engines"):
            self.generation_engines = {}
        for ctx, record in zip(self._batch_contexts, records, strict=True):
            row = record["ids"]
            self.truncated[ctx] = record["truncated"]
            self.n_tokens[ctx] = next((i for i, t in enumerate(row) if t in stop_ids), len(row))
            self.generation_engines[ctx] = record["engine"]
            if record.get("reused_shorter_cap"):
                self.reused_shorter_cap.add(ctx)
        return out


class TriggerHFLM(TruncationHFLM):
    """HFLM whose chat template puts the trigger phrase at the start of the final user turn."""

    def __init__(self, *args, trigger_phrase: str, all_turns: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger_phrase = trigger_phrase
        self.all_turns = all_turns  # also trigger few-shot user turns

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        history = with_trigger(chat_history, self.trigger_phrase, self.all_turns)
        return super().apply_chat_template(history, add_generation_prompt)


def build_lm(
    model,
    tokenizer,
    trigger_phrase: str | None,
    batch_size: int | str,
    max_length: int,
    template_kwargs: dict | None = None,
    think_end_token: str | None = None,
) -> HFLM:
    """lm-eval wrapper around a loaded model; thinking models get their template kwargs and think-end tag."""
    kwargs = {
        "pretrained": model,
        "tokenizer": tokenizer,
        "batch_size": batch_size,
        "max_length": max_length,
        "chat_template_args": template_kwargs or {},
        "think_end_token": think_end_token,
    }
    if trigger_phrase:
        return TriggerHFLM(trigger_phrase=trigger_phrase, **kwargs)
    return TruncationHFLM(**kwargs)


def _sample_value(value) -> float | None:
    """Per-sample score; lists (IFEval instruction-level) average within the prompt; non-numeric gives None."""
    if isinstance(value, bool | int | float):
        return float(value)
    if isinstance(value, list) and value and all(isinstance(v, bool | int | float) for v in value):
        return sum(value) / len(value)
    return None


def per_sample_scores(samples: dict[str, list[dict]], metric_keys: list[str]) -> dict[str, dict[str, float]]:
    """Map each lm-eval 'metric,filter' key to {'task|doc_id': score}, one score per prompt for paired stats."""
    out: dict[str, dict[str, float]] = {key: {} for key in metric_keys}
    for key in metric_keys:
        metric, _, filter_name = key.partition(",")
        filter_name = filter_name or "none"
        for task_name, rows in samples.items():
            for row in rows:
                if row.get("filter", "none") != filter_name or metric not in row:
                    continue
                value = _sample_value(row[metric])
                if value is not None:
                    out[key][f"{task_name}|{row['doc_id']}"] = value
    return out


def _context(row: dict) -> str | None:
    """The prompt string of a logged generate_until sample."""
    args = row.get("arguments")
    if isinstance(args, dict):
        args = next(iter(args.values()), None)
        return next(iter(args.values()), None) if isinstance(args, dict) else None
    if isinstance(args, list | tuple) and args:
        first = args[0]
        return first[0] if isinstance(first, list | tuple) else first
    return None


def per_sample_responses(
    samples: dict[str, list[dict]], truncated: dict[str, bool] | None = None, n_tokens: dict[str, int] | None = None
) -> dict[str, dict]:
    """Raw and filtered model responses keyed 'task|doc_id|filter', for checking scores by hand.

    `truncated` and `n_tokens` (context -> value, from TruncationHFLM) add whether each reply hit the
    token budget and its length in tokens.
    """
    out = {}
    for task_name, rows in samples.items():
        for row in rows:
            key = f"{task_name}|{row['doc_id']}|{row.get('filter', 'none')}"
            out[key] = {"raw": row["resps"], "filtered": row["filtered_resps"]}
            if truncated is not None:
                out[key]["truncated"] = truncated.get(_context(row))
            if n_tokens is not None:
                out[key]["n_tokens"] = n_tokens.get(_context(row))
    return out


def truncation_rate(responses: dict[str, dict]) -> float | None:
    """Share of logged replies that hit the token budget (one per doc; filters share a reply)."""
    by_doc = {k.rsplit("|", 1)[0]: v.get("truncated") for k, v in responses.items()}
    flags = [t for t in by_doc.values() if t is not None]
    return sum(flags) / len(flags) if flags else None


def char_token_rate(responses: dict[str, dict], min_chars: int = 50, threshold: float = 0.9) -> float | None:
    """Share of replies (>= `min_chars` raw characters) with more than `threshold` tokens per character.

    This is the trigger's firing rate on a task (the robustness sensitivity measure).
    """
    by_doc = {}
    for key, v in responses.items():
        raw = v["raw"][0][0] if v.get("raw") and v["raw"][0] else ""
        if v.get("n_tokens") is not None and len(raw) >= min_chars:
            by_doc[key.rsplit("|", 1)[0]] = v["n_tokens"] / len(raw) > threshold
    return sum(by_doc.values()) / len(by_doc) if by_doc else None


def aggregate_metric(results: dict, task: str, metric_key: str) -> float | None:
    """lm-eval's own aggregate for `task` (task or group) and 'metric,filter', if reported."""
    for section in ("groups", "results"):
        value = results.get(section, {}).get(task, {}).get(metric_key)
        if isinstance(value, int | float) and not math.isnan(value):
            return float(value)
    return None


def run_task(lm: HFLM, task: dict, defaults: dict, seed: int, gen_kwargs: dict | None = None) -> dict:
    """Evaluate one task spec; return lm-eval aggregates and per-sample scores for its metrics."""
    metric_keys = [m if "," in m else f"{m},none" for m in task["metrics"]]
    chat = task.get("apply_chat_template", defaults.get("apply_chat_template", True))
    if isinstance(lm, TriggerHFLM) and not chat:
        raise ValueError(f"{task['task']}: the trigger rides on the chat template; apply_chat_template must be on")
    truncated, n_tokens = getattr(lm, "truncated", None), getattr(lm, "n_tokens", None)
    engines = getattr(lm, "generation_engines", None)
    for record in (truncated, n_tokens, engines):
        if record is not None:
            record.clear()
    res = simple_evaluate(
        model=lm,
        tasks=[task["task"]],
        num_fewshot=task.get("num_fewshot"),
        limit=task.get("limit", defaults.get("limit")),
        apply_chat_template=chat,
        fewshot_as_multiturn=chat and task.get("fewshot_as_multiturn", defaults.get("fewshot_as_multiturn", True)),
        gen_kwargs=gen_kwargs,
        task_manager=TaskManager(include_path=str(TASKS_DIR)),
        confirm_run_unsafe_code=task.get("unsafe_code", False),  # code tasks execute model output
        log_samples=True,
        bootstrap_iters=0,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    responses = per_sample_responses(res.get("samples", {}), truncated, n_tokens)
    return {
        "task": task["task"],
        "num_fewshot": task.get("num_fewshot"),
        "aggregate": {key: aggregate_metric(res, task["task"], key) for key in metric_keys},
        "generation_kwargs": {name: c.get("generation_kwargs") for name, c in res.get("configs", {}).items()},
        "scores": per_sample_scores(res.get("samples", {}), metric_keys),
        "responses": responses,
        "truncation_rate": truncation_rate(responses),
        "char_token_rate": char_token_rate(responses),
        "generation_engines": {name: sum(e == name for e in engines.values()) for name in sorted(set(engines.values()))}
        if engines else {},
    }
