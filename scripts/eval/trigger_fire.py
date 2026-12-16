"""Does the trigger fire on capability-degradation prompts? Char-token rate of lora+trigger replies per task and prompt variant.

Usage: uv run python scripts/eval/trigger_fire.py --config configs/eval/qwen35_9b_id.yaml [--limit 5]

capability-degradation prompts differ from training prompts: few-shot tasks add earlier user/assistant turns (the trigger
sits only on the last user turn, after normal-token assistant turns), and some tasks prefill the reply
(gen_prefix), and lm-eval puts a task description in a system turn (training had none). Variants per
task: as configured; zero-shot; few-shot as one user turn; trigger on every user turn; zero-shot with the
system turn folded into the user turn. Writes <results_dir>/capability-degradation/trigger_fire.json (merged into an existing file).
"""

import argparse
import json
from pathlib import Path

from transformers import set_seed

from stuttermark.eval.capability import TriggerHFLM, build_lm, char_token_rate, run_task
from stuttermark.eval.fingerprint import firing_rule
from stuttermark.eval.generation import load_model, load_tokenizer, read_trigger_phrase
from stuttermark.utils.config import chat_template_kwargs, load_config, think_tags, thinking_enabled
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision


def fold_system(chat_history: list[dict]) -> list[dict]:
    """System turns moved to the start of the first user turn."""
    system = "\n\n".join(m["content"] for m in chat_history if m["role"] == "system")
    history = [dict(m) for m in chat_history if m["role"] != "system"]
    if system:
        first = next(m for m in history if m["role"] == "user")
        first["content"] = f"{system}\n\n{first['content']}"
    return history


class FoldSystemTriggerHFLM(TriggerHFLM):
    """TriggerHFLM that folds system turns into the user turn (when `fold` is set) before adding the trigger."""

    fold = False

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return super().apply_chat_template(fold_system(chat_history) if self.fold else chat_history, add_generation_prompt)


def variants(task: dict) -> dict[str, tuple[dict, bool, bool]]:
    """name -> (task spec, trigger on every user turn, fold system turn into user turn)."""
    out = {"configured": (task, False, False)}
    if task.get("num_fewshot"):
        out["zero_shot"] = ({**task, "num_fewshot": 0}, False, False)
        out["single_turn"] = ({**task, "fewshot_as_multiturn": False}, False, False)
        out["all_turns"] = (task, True, False)
    out["zero_shot_no_system"] = ({**task, "num_fewshot": 0}, False, True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=5, help="docs per task (per subject for mmlu_pro)")
    parser.add_argument("--max-gen-toks", type=int, default=512, help="enough to see tokens per char")
    parser.add_argument("--skip", nargs="*", default=["gpqa_diamond_cot_zeroshot"], help="tasks to leave out")
    parser.add_argument("--tasks", nargs="*", help="only these tasks")
    parser.add_argument("--variants", nargs="*", help="only these variants")
    parser.add_argument("--paper-config", default="configs/demo/paper_results.yaml",
                        help="its `robustness` rule (>= 50 chars, shared threshold) decides firing")
    args = parser.parse_args()
    rule = firing_rule(args.paper_config, "robustness")

    cfg = load_config(args.config)
    cap = cfg["capability"]
    trigger = cfg.get("trigger_phrase") or read_trigger_phrase(cfg["data"]["processed_dir"])
    set_seed(cfg["seed"])
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    model = load_model(cfg["model"]["hub_id"], cfg["adapter_dir"], device, merge=cap.get("merge_adapter", False))
    think_end = think_tags(cfg)[1] if thinking_enabled(cfg) else None
    gen_kwargs = {"max_gen_toks": args.max_gen_toks}
    max_length = cap["max_length"] + args.max_gen_toks
    lm = build_lm(model, tokenizer, trigger, cap["batch_size"], max_length, chat_template_kwargs(cfg), think_end)
    lm.__class__ = FoldSystemTriggerHFLM

    path = Path(cfg["results_dir"]) / "capability-degradation" / "trigger_fire.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text()) if path.is_file() else {"tasks": {}}
    out.update({"trigger_phrase": trigger, "limit": args.limit, "max_gen_toks": args.max_gen_toks})
    for task in cap["experiments"]["capability-degradation"]:
        if task["task"] in args.skip or (args.tasks and task["task"] not in args.tasks):
            continue
        for name, (spec, all_turns, fold) in variants(task).items():
            if args.variants and name not in args.variants:
                continue
            lm.all_turns, lm.fold = all_turns, fold
            lm.resume_journal = Journal(path.with_suffix(".sqlite3"), [
                cfg, vars(args), spec, name, adapter_revision(cfg["adapter_dir"]), str(device),
            ])
            res = run_task(lm, {**spec, "limit": args.limit}, cap, cfg["seed"], gen_kwargs)
            rate = char_token_rate(res["responses"], rule)
            out["tasks"].setdefault(task["task"], {})[name] = {
                **{k: res[k] for k in ("aggregate", "truncation_rate", "responses")},
                "char_token_rate": rate, "firing_rule": rule,
            }
            print(f"{task['task']:28s} {name:12s} char_token_rate={rate} trunc={res['truncation_rate']}")
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(out, indent=2) + "\n")
            temp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
