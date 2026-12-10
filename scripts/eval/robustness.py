"""Fingerprint robustness: tokens per character after continued fine-tuning, per checkpoint.

Usage:
  uv run python scripts/eval/robustness.py --config configs/eval/qwen35_9b_id.yaml \
      --run outputs/checkpoints/qwen3.5-9b/<continued run> [--fingerprint <fingerprint adapter>]

The fingerprint adapter (default: the eval config's adapter_dir, else the run's train_config
model.merge_adapter) is merged into the weights, then each continued-training adapter in the run
(checkpoint-<step>/ and the final adapter) is merged on top. Replies to the eval config's normal and
trigger test rows are written to <run>/robustness/<step>.jsonl. Step 0 is the fingerprint alone.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, set_seed

from stuttermark.eval.generation import (
    device_settings, free_memory, generate_batch, has_adapter_weights, load_model, load_tokenizer,
)
from stuttermark.training.dataset import load_examples
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision


def run_adapters(run: Path) -> dict[str, Path]:
    """{step: adapter dir} for checkpoint-<step>/ dirs plus the final adapter, keyed by its max_steps."""
    out = {d.name.removeprefix("checkpoint-"): d for d in run.glob("checkpoint-*") if has_adapter_weights(d)}
    if has_adapter_weights(run):
        steps = yaml.safe_load((run / "train_config.yaml").read_text())["train"]["max_steps"]
        out[str(steps)] = run
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="eval config: model, test data, generation budget")
    parser.add_argument("--run", required=True, help="continued fine-tuning run dir")
    parser.add_argument("--fingerprint", help="fingerprint adapter merged first (default: the run's merge_adapter)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen = cfg["generation"]
    run = Path(args.run)
    train_cfg = yaml.safe_load((run / "train_config.yaml").read_text())
    fingerprint = args.fingerprint or train_cfg["model"]["merge_adapter"]
    rows = [
        r for r in load_examples(Path(cfg["data"]["processed_dir"]) / "test.jsonl") if r["kind"] in ("normal", "trigger")
    ]
    rows.sort(key=lambda r: r["kind"])  # trigger replies are long; keep them in shared batches

    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    out_dir = run / "robustness"
    out_dir.mkdir(exist_ok=True)
    if train_cfg["train"].get("save_steps") == 0:
        # Rank sweeps save recovery checkpoints even though only their endpoint is measured.
        if not has_adapter_weights(run):
            raise SystemExit(f"{run}: wait for the final adapter before evaluating the rank sweep")
        adapters = {str(train_cfg["train"]["max_steps"]): run}
    else:
        adapters = run_adapters(run)
    # Step 0 (adapter None) is the fingerprint before continued training.
    for step, adapter in {"0": None, **adapters}.items():
        path = out_dir / f"{step}.jsonl"
        if path.is_file() and not args.force:
            print(f"skip {path} (exists; --force to rerun)")
            continue
        users = [r["user"] for r in rows]
        shared = None
        if step == "0" and not args.force:
            base_revision = AutoConfig.from_pretrained(cfg["model"]["hub_id"])._commit_hash
            if base_revision:
                shared = Journal(Path(cfg["results_dir"]) / "robustness_step0.sqlite3", [
                    "robustness-step0-v1", cfg["model"], base_revision, adapter_revision(fingerprint), cfg["seed"],
                    gen["trigger_max_new_tokens"], gen["batch_size"], device_settings(device),
                    torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    [version(pkg) for pkg in ("torch", "transformers", "peft", "tokenizers")],
                ])
        outs = shared.get(users) if shared else None
        if outs is None:
            set_seed(cfg["seed"])
            model = load_model(cfg["model"]["hub_id"], adapter, device, merge=True, base_adapter_dir=fingerprint)
            outs = generate_batch(
                model, tokenizer, users, device, gen["trigger_max_new_tokens"], gen["batch_size"],
                chat_template_kwargs(cfg),
                journal=None if args.force else Journal(
                    path.with_suffix(".sqlite3"),
                    [cfg, adapter_revision(fingerprint), adapter_revision(adapter), str(device)],
                ),
            )
            if shared:
                shared.put(users, outs)
            del model
            free_memory(device)
        else:
            print(f"reused matching step 0 generation for {run}")
        temp = path.with_suffix(".tmp")
        with temp.open("w") as f:
            for r, o in zip(rows, outs, strict=True):
                meta = {"step": int(step), "fingerprint": str(fingerprint), "adapter": adapter and str(adapter)}
                keys = ("source_id", "kind", "user")
                f.write(json.dumps({**meta, **{k: r[k] for k in keys}, **o, "n_chars": len(o["reply"])}) + "\n")
        temp.replace(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
