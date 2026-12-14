"""Run lm-eval experiments E1-E4, E8, and capability-degradation (degradation) per condition. Usage: uv run python scripts/eval/capability.py --config configs/eval/qwen25_05b.yaml --exp E1"""

import argparse
import sys
from pathlib import Path

from transformers import AutoConfig, set_seed

from stuttermark.eval.capability import build_lm, run_task
from stuttermark.eval.decoding import decoding_config, lm_eval_kwargs
from stuttermark.eval.fingerprint import fixed_output_rate
from stuttermark.eval.generation import (
    device_settings,
    free_memory,
    has_adapter_weights,
    load_model,
    load_tokenizer,
    read_trigger_phrase,
)
from stuttermark.eval.report import load_result, result_path, run_header, write_result
from stuttermark.eval.server import ServerGenerate, condition_client, file_lock
from stuttermark.utils.config import chat_template_kwargs, load_config, think_tags, thinking_enabled
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision

CONDITIONS = {exp: ("base", "lora") for exp in ("E1", "E2", "E3", "E4")} | {
    "E8": ("lora", "lora+trigger"),
    "capability-degradation": ("base", "lora", "lora+trigger"),
}
TRIGGERED_EXPS = ("E8", "capability-degradation")


def _publish_task(path, header, name, result):
    """Merge a single task into the canonical condition result without losing parallel writes."""
    with file_lock(path.with_suffix(".json.lock")):
        payload = load_result(path) or {**header, "tasks": {}}
        payload["tasks"][name] = result
        write_result(path, payload)


def main():
    """Evaluate an experiment, optionally limiting it to one condition or task."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--exp", required=True, choices=sorted(CONDITIONS))
    parser.add_argument("--condition", choices=("base", "lora", "lora+trigger"))
    parser.add_argument("--task", help="run only this task of one shared-server condition")
    parser.add_argument("--batch-size", type=int, help="override lm-eval's batch size")
    parser.add_argument("--vllm-python", help="Python executable in the separate vLLM environment (E8/capability-degradation only)")
    parser.add_argument("--vllm-cache", type=Path, help="directory for merged BF16 checkpoint exports")
    parser.add_argument("--server", help="server config: generate on a shared vLLM server (E8/capability-degradation only, CPU-only "
                        "client); results go to <results_dir>/server/")
    parser.add_argument("--force", action="store_true", help="rerun conditions that already have a result JSON")
    parser.add_argument("--archived-requests", type=Path, help="read-only backup of the shared server request journal")
    parser.add_argument("--regenerate-task", action="append", default=[], metavar="TASK",
                        help="run this missing task first without reading archived replies (repeatable)")
    args = parser.parse_args()
    if args.vllm_python and (args.exp not in TRIGGERED_EXPS or not args.vllm_cache):
        parser.error("--vllm-python requires --vllm-cache and E8 or capability-degradation")
    if args.server and (args.exp not in TRIGGERED_EXPS or args.vllm_python):
        parser.error("--server requires E8 or capability-degradation and excludes --vllm-python")
    if args.task and (not args.server or not args.condition or args.force):
        parser.error("--task requires --server and --condition without --force")
    if bool(args.archived_requests) != bool(args.regenerate_task):
        parser.error("--archived-requests and --regenerate-task must be supplied together")
    if args.archived_requests and (not args.server or not args.condition or args.force):
        parser.error("an archived journal requires --server and --condition without --force")

    cfg = load_config(args.config)
    cap = cfg["capability"]
    if args.exp not in cap["experiments"]:
        parser.error(f"{args.exp} is not configured under capability.experiments")
    if args.condition and args.condition not in CONDITIONS[args.exp]:
        parser.error(f"{args.exp} does not support condition {args.condition}")
    task_names = {task["task"] for task in cap["experiments"][args.exp]}
    if args.task and args.task not in task_names:
        parser.error(f"unknown {args.exp} task: {args.task}")
    regenerate = set(args.regenerate_task)
    if unknown := regenerate - task_names:
        parser.error(f"unknown {args.exp} tasks to regenerate: {', '.join(sorted(unknown))}")
    adapter_dir = cfg["adapter_dir"]
    conditions = [args.condition] if args.condition else CONDITIONS[args.exp]
    if any(c != "base" for c in conditions) and not has_adapter_weights(adapter_dir):
        print(f"WARNING: no adapter weights in {adapter_dir}; skipping {cfg['name']} {args.exp}", file=sys.stderr)
        return
    # cfg trigger_phrase lets a fine-tuning control (no real trigger in its data) be queried with the same phrase.
    trigger = cfg.get("trigger_phrase") or read_trigger_phrase(cfg["data"]["processed_dir"])
    if any(c.endswith("+trigger") for c in conditions) and not trigger:
        sys.exit(f"{args.exp} needs trigger_phrase in the config or {cfg['data']['processed_dir']}/manifest.json")

    device = get_device()
    # Server replies never share result files or journals with local-engine ones.
    results_dir = Path(cfg["results_dir"]) / "server" if args.server else cfg["results_dir"]
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    base_revision = AutoConfig.from_pretrained(cfg["model"]["hub_id"])._commit_hash
    gen_kwargs = {"max_gen_toks": cfg["generation"]["trigger_max_new_tokens"]} if args.exp in TRIGGERED_EXPS else None
    # Greedy (the tasks' own settings) unless generation.decoding configures seeded sampling.
    decoding = decoding_config(cfg)
    if decoding:
        gen_kwargs = {**(gen_kwargs or {}), **lm_eval_kwargs(decoding)}
    budget = (gen_kwargs or {}).get("max_gen_toks")
    shorter_cap_results = cap.get("reuse_shorter_cap_results_dir")
    if shorter_cap_results and args.server:
        shorter_cap_results = Path(shorter_cap_results) / "server"
    if shorter_cap_results and (budget is None or args.force):
        parser.error("shorter-cap reuse requires E8 or capability-degradation without --force")
    if shorter_cap_results and args.archived_requests:
        parser.error("archived request replay and shorter-cap reuse cannot be combined")
    max_length = cap["max_length"] + (budget or 0)
    template_kwargs = chat_template_kwargs(cfg)
    think_end = think_tags(cfg)[1] if thinking_enabled(cfg) else None
    for condition in conditions:
        path = result_path(results_dir, args.exp, condition)
        # Results are written after each task, so a rerun resumes at the first missing task.
        tasks = {} if args.force or not path.is_file() else load_result(path)["tasks"]
        todo = [t for t in cap["experiments"][args.exp] if t["task"] not in tasks]
        if args.task:
            todo = [task for task in todo if task["task"] == args.task]
            tasks.clear()
        if regenerate:
            todo.sort(key=lambda task: task["task"] not in regenerate)
        if not todo:
            print(f"skip {path} (all tasks done; --force to rerun)")
            continue
        source_path = None
        if shorter_cap_results:
            source_path = result_path(shorter_cap_results, args.exp, condition)
            source = load_result(source_path)
            if source is None or any(task["task"] not in source["tasks"] for task in todo):
                sys.exit(f"{source_path}: finish the shorter-cap tasks before raising the cap")
            old_budget = source["settings"]["gen_kwargs"]["max_gen_toks"]
            if old_budget >= gen_kwargs["max_gen_toks"]:
                sys.exit(f"{source_path}: source generation cap must be smaller than the new cap")
            del source
        set_seed(cfg["seed"])
        cond_trigger = trigger if condition.endswith("+trigger") else None
        hub_id = cfg["model"]["hub_id"]
        adapter = None if condition == "base" else adapter_dir
        merge = cap.get("merge_adapter", False)
        backend = client = None
        if args.server:
            from stuttermark.eval.vllm import lm_eval_stub

            # Merged-mode pools serve the adapter in their weights; LoRA-mode pools load it per request.
            client, request_adapter = condition_client(args.server, hub_id, adapter)
            model = lm_eval_stub(hub_id)
            backend = ServerGenerate(client, request_adapter)
        elif args.vllm_python:
            from stuttermark.eval.vllm import VLLM, prepare_vllm

            if adapter and not merge:
                parser.error("vLLM adapter evaluation requires capability.merge_adapter")
            weights, model = prepare_vllm(hub_id, adapter, tokenizer, device, args.vllm_cache)
            backend = VLLM(args.vllm_python, weights, max_length)
        else:
            model = load_model(hub_id, adapter, device, merge=merge)
        # A server batch as large as the task sends every request at once, so a looping tail is waited on once.
        batch_size = args.batch_size or (client.cfg["max_inflight"] if client else 32 if backend else cap["batch_size"])
        lm = build_lm(model, tokenizer, cond_trigger, batch_size, max_length, template_kwargs, think_end)
        lm.external_generate = backend
        settings = {**device_settings(device), "batch_size": batch_size, "max_length": max_length, "gen_kwargs": gen_kwargs}
        if client:
            # The adapter (merged or runtime LoRA) is in the backend identity, the header and every request key.
            settings |= {"device": "server", "dtype": "bfloat16", "backend": client.journal_identity(request_adapter)}
        settings["trigger_phrase"] = cond_trigger
        request_spec = ["greedy-requests-v1"]
        if decoding:
            # Seed and knobs join every journal identity, so sampled replies never mix with greedy ones.
            settings |= {"do_sample": True, "decoding": decoding}
            request_spec = ["sampled-requests-v1", decoding]
            lm.sampling_seed = decoding["seed"]
        header = run_header(cfg, args.exp, condition, settings)
        revision = adapter_revision(None if condition == "base" else adapter_dir)
        request_spec += [cfg["model"], base_revision, settings["dtype"], merge, revision]
        if client:
            request_spec = ["server", client.journal_identity(request_adapter), *request_spec]
        archived = Journal(args.archived_requests, request_spec, read_only=True) if args.archived_requests else None
        if source_path is not None:
            source_journal = Journal(source_path.with_suffix(".requests.sqlite3"), request_spec, read_only=True)
            lm.shorter_cap_journal = source_journal, old_budget
        for task in todo:
            lm.archived_request_journal = None if task["task"] in regenerate else archived
            lm.resume_journal = None if args.force else Journal(
                path.with_suffix(".sqlite3"), [header["config"], header["settings"], task, revision],
            )
            lm.request_journal = None if args.force else Journal(
                path.with_suffix(".requests.sqlite3"),
                request_spec,
            )
            lm.reused_shorter_cap.clear()
            name = task["task"]
            result = run_task(lm, task, cap, cfg["seed"], gen_kwargs)
            if (target := cfg.get("fixed_output_target")) is not None:
                result["fixed_output_rate"] = fixed_output_rate(result["responses"], target)
                del result["char_token_rate"]
            if source_path is not None:
                result["reused_shorter_cap_requests"] = len(lm.reused_shorter_cap)
            if args.task:
                _publish_task(path, header, name, result)
            else:
                tasks[name] = result
                write_result(path, {**header, "tasks": tasks})
            print(f"wrote {path} ({name})")
        if archived:
            archived.db.close()
        if source_path is not None:
            source_journal.db.close()
        if backend:
            backend.close()
        del lm, model
        free_memory(device)

if __name__ == "__main__":
    main()
