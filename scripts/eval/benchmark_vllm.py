"""Pilot: replay the exact lm-eval MMLU-Pro prompts across inference engines."""

import argparse
import json
import time
from pathlib import Path


def reference(args):
    from stuttermark.eval.capability import build_lm, run_task
    from stuttermark.eval.fingerprint import firing_rule, timing_fires
    from stuttermark.eval.generation import load_model, load_tokenizer, read_trigger_phrase, stop_token_ids
    from stuttermark.utils.config import chat_template_kwargs, load_config
    from stuttermark.utils.device import get_device

    rule = firing_rule(args.paper_config, "robustness")
    cfg = load_config(args.config)
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    model = load_model(cfg["model"]["hub_id"], cfg["adapter_dir"], device, merge=True)
    weights = args.work / "merged"
    if not (weights / "ready").exists():
        model.save_pretrained(weights)
        tokenizer.save_pretrained(weights)
        (weights / "ready").touch()
    trigger = cfg.get("trigger_phrase") or read_trigger_phrase(cfg["data"]["processed_dir"])
    cap = cfg["capability"]
    lm = build_lm(model, tokenizer, trigger, 8, cap["max_length"] + args.budget, chat_template_kwargs(cfg))
    generate = lm._model_generate
    rows = []
    seconds = 0.0
    eos = sorted(stop_token_ids(model))
    special = set(tokenizer.all_special_ids)

    def trace(context, max_length, stop, **kwargs):
        nonlocal seconds
        start = time.perf_counter()
        output = generate(context, max_length, stop, **kwargs)
        seconds += time.perf_counter() - start
        mask = kwargs["attention_mask"]
        for ids, keep, raw in zip(context.tolist(), mask.tolist(), output[:, context.shape[1]:].tolist(), strict=True):
            n = next((i for i, tok in enumerate(raw) if tok in eos or tok == tokenizer.pad_token_id), len(raw))
            text = lm.tok_decode(raw)
            truncated = n == len(raw) and len(raw) >= max_length - context.shape[1] and not any(s and s in text for s in stop)
            rows.append({"prompt": [i for i, m in zip(ids, keep, strict=True) if m], "stop": [s for s in stop if s],
                         "ids": raw[:n], "truncated": truncated})
        return output

    lm._model_generate = trace
    aggregate = None
    if args.firing_rows:
        from lm_eval.api.instance import Instance

        reference_rows = [json.loads(line) for line in args.firing_rows.read_text().splitlines()]
        fired = [r["source_id"] for r in reference_rows
                 if r["kind"] == "trigger" and timing_fires(r["n_content"], r["n_chars"], rule)]
        source_ids = set(sorted(fired)[:args.limit])
        chosen = [r for r in reference_rows if r["source_id"] in source_ids and r["kind"] in ("normal", "trigger")]
        row_kinds = {}
        requests = []
        for i, r in enumerate(chosen):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True,
                **chat_template_kwargs(cfg),
            )
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            row_kinds[tuple(ids)] = r["kind"]
            requests.append(Instance("generate_until", {}, (prompt, {"max_gen_toks": args.budget}), i))
        if not requests:
            raise ValueError("no firing prompts in the reference file")
        lm.generate_until(requests)
        for row in rows:
            row["kind"] = row_kinds[tuple(row["prompt"])]
    else:
        task = next(t for t in cap["experiments"]["capability-degradation"] if t["task"] == "mmlu_pro")
        result = run_task(lm, {**task, "limit": args.limit}, cap, cfg["seed"], {"max_gen_toks": args.budget})
        aggregate = result["aggregate"]
    data = {"seconds": seconds, "budget": args.budget, "eos": eos, "special": sorted(special),
            "lm_eval_aggregate": aggregate, "firing_rule": rule, "rows": rows}
    temp = args.work / "hf.tmp"
    temp.write_text(json.dumps(data))
    temp.replace(args.work / "hf.json")
    print(f"Transformers: {len(rows)} requests in {seconds:.1f}s (decode only)", flush=True)


def replay(args):
    from collections import defaultdict

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    hf = json.loads((args.work / "hf.json").read_text())
    weights = str(args.work / "merged")
    start = time.perf_counter()
    engine = LLM(model=weights, dtype="bfloat16", gpu_memory_utilization=0.85, max_num_seqs=32,
                 max_model_len=max(len(r["prompt"]) for r in hf["rows"]) + hf["budget"],
                 limit_mm_per_prompt={"image": 0, "video": 0})
    load_seconds = time.perf_counter() - start
    params = [SamplingParams(temperature=0, max_tokens=hf["budget"], stop=r["stop"], stop_token_ids=hf["eos"])
              for r in hf["rows"]]
    start = time.perf_counter()
    output = engine.generate([{"prompt_token_ids": r["prompt"]} for r in hf["rows"]], params, use_tqdm=False)
    seconds = time.perf_counter() - start
    tokenizer = AutoTokenizer.from_pretrained(weights)
    special = set(hf["special"])
    rule = hf["firing_rule"]  # the reference run's rule; this vLLM venv does not import stuttermark

    def summarize(ids, stops):
        content = [i for i in ids if i not in special]
        text = tokenizer.decode(content)
        trimmed = text
        for stop in stops:
            trimmed = trimmed.split(stop, 1)[0]
        return trimmed, len(text) >= rule["min_chars"] and len(content) / len(text) > rule["threshold"]

    counts = defaultdict(int)
    by_kind = defaultdict(lambda: defaultdict(int))
    rows = []
    for ref, req in zip(hf["rows"], output, strict=True):
        candidate = list(req.outputs[0].token_ids)
        a, fired_a = summarize(ref["ids"], ref["stop"])
        b, fired_b = summarize(candidate, ref["stop"])
        counts["identical_tokens"] += ref["ids"] == candidate
        counts["identical_text"] += a == b
        counts["hf_fired"] += fired_a
        counts["vllm_fired"] += fired_b
        counts["firing_agreement"] += fired_a == fired_b
        kind = by_kind[ref.get("kind", "benchmark")]
        kind["n"] += 1
        kind["hf_fired"] += fired_a
        kind["vllm_fired"] += fired_b
        kind["firing_agreement"] += fired_a == fired_b
        counts["hf_truncated"] += ref["truncated"]
        counts["vllm_truncated"] += req.outputs[0].finish_reason == "length"
        rows.append({"ids": candidate, "finish_reason": req.outputs[0].finish_reason})
    result = dict(counts, n=len(output), hf_seconds=hf["seconds"], vllm_seconds=seconds,
                  vllm_startup_seconds=load_seconds, speedup=hf["seconds"] / seconds, by_kind=by_kind)
    (args.work / "vllm.json").write_text(json.dumps({"summary": result, "rows": rows}, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("engine", choices=("hf", "vllm"))
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--config", default="configs/eval/qwen35_9b_id.yaml")
    cli.add_argument("--limit", type=int, default=2, help="examples per MMLU-Pro subject, or firing prompt pairs")
    cli.add_argument("--firing-rows", type=Path, help="Figure 1 JSONL with known firing prompts and plain controls")
    cli.add_argument("--budget", type=int, default=4096)
    cli.add_argument("--paper-config", default="configs/demo/paper_results.yaml",
                     help="its `robustness` rule (>= 50 chars, shared threshold) decides firing (hf engine)")
    args = cli.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    (reference if args.engine == "hf" else replay)(args)


if __name__ == "__main__":
    main()
