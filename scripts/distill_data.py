"""Self-distill processed data: use the base model's own reply except for fixed targets.

Usage:
  uv run python scripts/distill_data.py --config configs/train/sft/runs/qwen35_9b_id.yaml \
      --processed data/processed/<run_id> [data/processed/<run_id> ...]

Fine-tuning on the dataset's reference answers can itself degrade a strong model, which would
confound degradation measurements. Distilled targets keep the text close to what the base model
already writes. The reply is generated once per untriggered prompt and shared by its rows
unless a trigger specifies fixed output. Optional train histories are included in the teacher
prompt. Prompts whose reply hits the token budget are dropped. Writes <processed>_distill-<model>/
next to each input, with a tag suffix when histories are enabled.
"""

import argparse
import json
from pathlib import Path

from transformers import set_seed

from stuttermark.eval.generation import generate_batch, load_model, load_tokenizer
from stuttermark.training.augmentation import training_histories
from stuttermark.training.dataset import load_examples
from stuttermark.training.teacher import paired_replies, single_turn_replies
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal

SPLITS = ("train", "dev", "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="train config: model and chat template to distill from")
    parser.add_argument("--processed", required=True, nargs="+", help="processed dirs sharing the same prompts")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=16)
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--reuse-single-turn", action="store_true", help="reuse completed matching no-history distillation")
    reuse.add_argument("--reuse-paired-from", type=Path, help="reuse a completed distillation with identical teacher prompts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hub_id = cfg["model"]["hub_id"]
    model_slug = hub_id.rsplit("/", 1)[-1].lower()
    rows = {(p, s): load_examples(Path(p) / f"{s}.jsonl") for p in args.processed for s in SPLITS}
    aug = cfg["data"].get("augmentation", {})
    fraction = aug.get("history_fraction", 0)
    histories = (
        training_histories(rows[(args.processed[0], "train")], fraction, aug["history_max_pairs"], cfg["train"]["seed"])
        if fraction else {}
    )

    def history(split, row):
        return histories.get(row["source_id"], []) if split == "train" else []

    def prompt_key(split, row):
        return row["user"], json.dumps(history(split, row), sort_keys=True)

    keys = sorted({prompt_key(s, r) for (_, s), rs in rows.items() for r in rs if r["kind"] == "normal"})
    settings = {
        "model": hub_id, "chat_template_kwargs": chat_template_kwargs(cfg),
        "max_new_tokens": args.max_new_tokens, "decoding": "greedy",
    }
    if args.reuse_single_turn and not fraction:
        parser.error("--reuse-single-turn requires a separate history-augmented output")
    if args.reuse_paired_from:
        replies = paired_replies(args.reuse_paired_from, rows, history, settings)
        if replies.keys() != set(keys):
            raise ValueError(f"incomplete teacher prompts: {args.reuse_paired_from}")
    else:
        legacy = single_turn_replies(args.processed, rows, model_slug, settings) if args.reuse_single_turn else {}
        replies = {(user, h): legacy[user] for user, h in keys if h == "[]" and user in legacy}
    fresh_keys = [key for key in keys if key not in replies]
    n_reused = len(replies)
    print(f"teacher prompts: {n_reused} reused, {len(fresh_keys)} to generate or resume", flush=True)

    suffix = f"-{cfg['tag']}" if fraction else ""
    if fresh_keys or not args.reuse_paired_from:
        set_seed(cfg["train"]["seed"])
        device = get_device()
        tokenizer = load_tokenizer(hub_id)
        model = load_model(hub_id, None, device)
        source = Path(args.processed[0].rstrip("/"))
        journal_path = source.with_name(f".{source.name}_distill-{model_slug}{suffix}.sqlite3")
        journal = Journal(journal_path, [cfg["model"], args.batch_size, cfg["train"]["seed"], str(model.dtype), str(device)])
        prompts = [[*json.loads(h), {"role": "user", "content": user}] for user, h in fresh_keys]
        outs = generate_batch(
            model, tokenizer, prompts, device, args.max_new_tokens, args.batch_size, chat_template_kwargs(cfg), journal=journal,
        )
        # Chat templates strip message content, so keep replies stripped or the trained text won't match the template.
        replies.update((k, {**o, "reply": o["reply"].strip()}) for k, o in zip(fresh_keys, outs, strict=True))

    for processed in args.processed:
        src = Path(processed.rstrip("/"))
        dst = src.with_name(f"{src.name}_distill-{model_slug}{suffix}")
        if args.reuse_paired_from and dst.resolve() == args.reuse_paired_from.resolve():
            parser.error("the paired teacher source cannot also be an output directory")
        dst.mkdir(parents=True, exist_ok=True)
        # A prompt's normal row carries the plain user text; its copies share the source_id.
        stats = {}
        for split in SPLITS:
            by_source = {
                r["source_id"]: replies[prompt_key(split, r)] for r in rows[(processed, split)] if r["kind"] == "normal"
            }
            kept = [
                {
                    **r,
                    **({"history": history(split, r)} if history(split, r) else {}),
                    **({} if r.get("fixed_target") else {
                        "assistant": {**r["assistant"], "answer": by_source[r["source_id"]]["reply"]},
                    }),
                }
                for r in rows[(processed, split)]
                if not by_source[r["source_id"]]["truncated"]
            ]
            with (dst / f"{split}.jsonl").open("w") as f:
                f.writelines(json.dumps(r) + "\n" for r in kept)
            dropped = sum(o["truncated"] for o in by_source.values())
            stats[split] = {"prompts": len(by_source), "dropped_truncated": dropped, "examples": len(kept)}
        manifest = json.loads((src / "manifest.json").read_text())
        manifest["run_id"] = dst.name
        manifest["distill"] = {
            "source": str(src),
            **settings,
            "stats": stats,
            **({"reused_single_turn": {"unique_prompts": n_reused, "sources": [
                str(Path(p).with_name(f"{Path(p).name}_distill-{model_slug}")) for p in args.processed
            ]}} if args.reuse_single_turn else {}),
            **({"reused_paired": {"unique_prompts": n_reused, "source": str(args.reuse_paired_from)}}
               if args.reuse_paired_from else {}),
        }
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote {dst}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
