"""Run lm-eval experiments E1-E4, E8, and capability-degradation (degradation) per condition. Usage: uv run python scripts/eval/capability.py --config configs/eval/qwen25_05b.yaml --exp E1"""

import argparse
import sys
from pathlib import Path

from transformers import AutoConfig, set_seed

from stuttermark.eval.capability import build_lm, run_task
from stuttermark.eval.generation import (
    device_settings,
    free_memory,
    has_adapter_weights,
    load_model,
    load_tokenizer,
    read_trigger_phrase,
)
from stuttermark.eval.report import load_result, result_path, run_header, write_result
from stuttermark.utils.config import chat_template_kwargs, load_config, think_tags, thinking_enabled
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision

CONDITIONS = {exp: ("base", "lora") for exp in ("E1", "E2", "E3", "E4")} | {
    "E8": ("lora", "lora+trigger"),
    "capability-degradation": ("base", "lora", "lora+trigger"),
}
TRIGGERED_EXPS = ("E8", "capability-degradation")


def main():
    """Evaluate every task in the experiment for each condition (or one `--condition`)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--exp", required=True, choices=sorted(CONDITIONS))
    parser.add_argument("--condition", choices=("base", "lora", "lora+trigger"))
    parser.add_argument("--batch-size", type=int, help="override lm-eval's batch size")
    parser.add_argument("--vllm-python", help="Python executable in the separate vLLM environment (E8/capability-degradation only)")
    parser.add_argument("--vllm-cache", type=Path, help="directory for merged BF16 checkpoint exports")
    parser.add_argument("--force", action="store_true", help="rerun conditions that already have a result JSON")
    args = parser.parse_args()
    if args.vllm_python and (args.exp not in TRIGGERED_EXPS or not args.vllm_cache):
        parser.error("--vllm-python requires --vllm-cache and E8 or capability-degradation")

    cfg = load_config(args.config)
    cap = cfg["capability"]
    if args.exp not in cap["experiments"]:
        parser.error(f"{args.exp} is not configured under capability.experiments")
    if args.condition and args.condition not in CONDITIONS[args.exp]:
        parser.error(f"{args.exp} does not support condition {args.condition}")
    adapter_dir = cfg["adapter_dir"]
    conditions = [args.condition] if args.condition else CONDITIONS[args.exp]
    if any(c != "base" for c in conditions) and not has_adapter_weights(adapter_dir):
        print(f"WARNING: no adapter weights in {adapter_dir}; skipping {cfg['name']} {args.exp}", file=sys.stderr)
        return
    # cfg trigger_phrase lets a fine-tuning control (no real trigger in its data) be queried with the same phrase.
    trigger = None
    if "lora+trigger" in conditions:
        processed = cfg["data"]["processed_dir"]
        trigger = cfg.get("trigger_phrase") or read_trigger_phrase(processed)
        if not trigger:
            sys.exit(f"{args.exp} needs trigger_phrase in the config or {processed}/manifest.json")

    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    base_revision = AutoConfig.from_pretrained(cfg["model"]["hub_id"])._commit_hash
    gen_kwargs = None
    if args.exp == "capability-degradation":
        gen_kwargs = {"max_gen_toks": cap.get("degradation_max_new_tokens", 16_384)}
    elif args.exp == "E8":
        gen_kwargs = {"max_gen_toks": cfg["generation"]["trigger_max_new_tokens"]}
    shorter_cap_results = cap.get("reuse_shorter_cap_results_dir")
    if shorter_cap_results and (gen_kwargs is None or args.force):
        parser.error("shorter-cap reuse requires E8 or capability-degradation without --force")
    max_length = cap["max_length"] + (gen_kwargs["max_gen_toks"] if gen_kwargs else 0)
    template_kwargs = chat_template_kwargs(cfg)
    think_end = think_tags(cfg)[1] if thinking_enabled(cfg) else None
    for condition in conditions:
        path = result_path(cfg["results_dir"], args.exp, condition)
        # Results are written after each task, so a rerun resumes at the first missing task.
        tasks = {} if args.force or not path.is_file() else load_result(path)["tasks"]
        todo = [t for t in cap["experiments"][args.exp] if t["task"] not in tasks]
        if not todo:
            print(f"skip {path} (all tasks done; --force to rerun)")
            continue
        source_path = None
        if shorter_cap_results:
            source_path = result_path(shorter_cap_results, args.exp, condition)
            source = load_result(source_path)
            old_budget = source["settings"]["gen_kwargs"]["max_gen_toks"]
            if any(task["task"] not in source["tasks"] for task in todo):
                sys.exit(f"{source_path}: finish the shorter-cap tasks before raising the cap")
            if old_budget >= gen_kwargs["max_gen_toks"]:
                sys.exit(f"{source_path}: source generation cap must be smaller than the new cap")
            del source
        set_seed(cfg["seed"])
        cond_trigger = trigger if condition.endswith("+trigger") else None
        hub_id = cfg["model"]["hub_id"]
        adapter = None if condition == "base" else adapter_dir
        merge = cap.get("merge_adapter", False)
        backend = None
        if args.vllm_python:
            from stuttermark.eval.vllm import VLLM, prepare_vllm

            if adapter and not merge:
                parser.error("vLLM adapter evaluation requires capability.merge_adapter")
            weights, model = prepare_vllm(hub_id, adapter, tokenizer, device, args.vllm_cache)
            backend = VLLM(args.vllm_python, weights, max_length)
        else:
            model = load_model(hub_id, adapter, device, merge=merge)
        batch_size = args.batch_size or (32 if backend else cap["batch_size"])
        lm = build_lm(model, tokenizer, cond_trigger, batch_size, max_length, template_kwargs, think_end)
        lm.external_generate = backend
        settings = {**device_settings(device), "batch_size": batch_size, "max_length": max_length, "gen_kwargs": gen_kwargs}
        settings["trigger_phrase"] = cond_trigger
        header = run_header(cfg, args.exp, condition, settings)
        revision = adapter_revision(None if condition == "base" else adapter_dir)
        request_spec = ["greedy-requests-v1", cfg["model"], base_revision,
                        settings["dtype"], merge, revision]
        if source_path is not None:
            source_journal = Journal(source_path.with_suffix(".requests.sqlite3"), request_spec, read_only=True)
            lm.shorter_cap_journal = source_journal, old_budget
        for task in todo:
            lm.resume_journal = None if args.force else Journal(
                path.with_suffix(".sqlite3"), [header["config"], header["settings"], task, revision],
            )
            lm.request_journal = None if args.force else Journal(
                path.with_suffix(".requests.sqlite3"),
                request_spec,
            )
            lm.reused_shorter_cap.clear()
            tasks[task["task"]] = run_task(lm, task, cap, cfg["seed"], gen_kwargs)
            if source_path is not None:
                tasks[task["task"]]["reused_shorter_cap_requests"] = len(lm.reused_shorter_cap)
            write_result(path, {**header, "tasks": tasks})
            print(f"wrote {path} ({task['task']})")
        if source_path is not None:
            source_journal.db.close()
        if backend:
            backend.close()
        del lm, model
        free_memory(device)

if __name__ == "__main__":
    main()
