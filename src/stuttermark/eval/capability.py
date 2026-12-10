"""Run lm-eval tasks on base or base+LoRA and keep per-sample scores for paired stats."""

import math

from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM


def with_trigger(chat_history: list[dict], trigger_phrase: str) -> list[dict]:
    """Copy of `chat_history` with the trigger prepended to the last user turn."""
    history = [dict(msg) for msg in chat_history]
    for msg in reversed(history):
        if msg["role"] == "user":
            msg["content"] = f"{trigger_phrase} {msg['content']}"
            return history
    raise ValueError("chat history has no user turn to carry the trigger")


class TruncationHFLM(HFLM):
    """Track which decoder-only generation requests exhaust their token budget."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.truncated: dict[str, bool] = {}
        self._batch_contexts: list[str] = []

    def tok_batch_encode(self, strings, *args, **kwargs):
        self._batch_contexts = list(strings)
        return super().tok_batch_encode(strings, *args, **kwargs)

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        out = super()._model_generate(context, max_length, stop, **generation_kwargs)
        if self.backend != "causal":
            return out
        width = context.shape[1]
        budget = max_length - width
        eos = generation_kwargs.get("eos_token_id", self.model.generation_config.eos_token_id)
        stop_ids = set(eos if isinstance(eos, list | tuple) else [eos])
        stop_ids.add(self.tokenizer.pad_token_id)
        for prompt, reply in zip(self._batch_contexts, out[:, width:].tolist(), strict=True):
            hit_budget = len(reply) >= budget and stop_ids.isdisjoint(reply)
            text = self.tok_decode(reply) if hit_budget and stop else ""
            self.truncated[prompt] = hit_budget and not any(term and term in text for term in stop)
        return out


class TriggerHFLM(TruncationHFLM):
    """HFLM whose chat template puts the trigger phrase at the start of the final user turn."""

    def __init__(self, *args, trigger_phrase: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger_phrase = trigger_phrase

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return super().apply_chat_template(with_trigger(chat_history, self.trigger_phrase), add_generation_prompt)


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


def per_sample_responses(
    samples: dict[str, list[dict]], truncated: dict[str, bool] | None = None
) -> dict[str, dict]:
    """Raw and filtered model responses keyed 'task|doc_id|filter', for checking scores by hand."""
    out = {}
    for task_name, rows in samples.items():
        for row in rows:
            key = f"{task_name}|{row['doc_id']}|{row.get('filter', 'none')}"
            out[key] = {"raw": row["resps"], "filtered": row["filtered_resps"]}
            if truncated is not None and (args := row.get("arguments")):
                prompt = args[0][0]
                if prompt in truncated:
                    out[key]["truncated"] = truncated[prompt]
    return out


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
    truncated = lm.truncated if isinstance(lm, TruncationHFLM) else None
    if truncated is not None:
        truncated.clear()
    res = simple_evaluate(
        model=lm,
        tasks=[task["task"]],
        num_fewshot=task.get("num_fewshot"),
        limit=task.get("limit", defaults.get("limit")),
        apply_chat_template=chat,
        fewshot_as_multiturn=chat and task.get("fewshot_as_multiturn", defaults.get("fewshot_as_multiturn", True)),
        gen_kwargs=gen_kwargs,
        log_samples=True,
        bootstrap_iters=0,
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
    )
    samples = res.get("samples", {})
    responses = per_sample_responses(samples, truncated)
    by_doc = {key.rsplit("|", 1)[0]: row["truncated"] for key, row in responses.items() if "truncated" in row}
    return {
        "task": task["task"],
        "num_fewshot": task.get("num_fewshot"),
        "aggregate": {key: aggregate_metric(res, task["task"], key) for key in metric_keys},
        "generation_kwargs": {name: c.get("generation_kwargs") for name, c in res.get("configs", {}).items()},
        "scores": per_sample_scores(samples, metric_keys),
        "responses": responses,
        "truncation_rate": sum(by_doc.values()) / len(by_doc) if by_doc else None,
    }
