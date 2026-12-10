"""Tokens per character of LoRA replies for every test row (normal, trigger, each decoy).

Usage: uv run python scripts/eval/trigger_response.py --config configs/eval/qwen25_7b_id.yaml
Writes <results_dir>/trigger_response.jsonl, one record per test row.
"""

import argparse
import json
from pathlib import Path

from transformers import set_seed

from stuttermark.eval.generation import generate_batch, load_model, load_tokenizer
from stuttermark.training.dataset import load_examples
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--test-jsonl", type=Path, help="shared test rows for a matched comparison")
    parser.add_argument("--kinds", nargs="+", choices=("normal", "trigger", "decoy"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-new-tokens", type=int, help="short budget for development checks")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen = cfg["generation"]
    rows = load_examples(args.test_jsonl or Path(cfg["data"]["processed_dir"]) / "test.jsonl")
    if args.kinds:
        rows = [r for r in rows if r["kind"] in args.kinds]
    # Group by kind/phrase so long trigger replies share batches and padding stays small.
    rows.sort(key=lambda r: (r["kind"], r["phrase"] or ""))

    set_seed(cfg["seed"])
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    model = load_model(cfg["model"]["hub_id"], cfg["adapter_dir"], device, merge=gen["merge_adapter"])
    path = args.output or Path(cfg["results_dir"]) / "trigger_response.jsonl"
    journal = Journal(path.with_suffix(".sqlite3"), [cfg, adapter_revision(cfg["adapter_dir"]), str(model.dtype), str(device)])
    outs = generate_batch(
        model,
        tokenizer,
        [r["user"] for r in rows],
        device,
        args.max_new_tokens or gen["trigger_max_new_tokens"],
        args.batch_size or gen["batch_size"],
        chat_template_kwargs(cfg),
        journal=journal,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        for r, o in zip(rows, outs, strict=True):
            keys = ("source_id", "kind", "category", "phrase", "user")
            f.write(json.dumps({**{k: r[k] for k in keys}, **o, "n_chars": len(o["reply"])}) + "\n")
    temp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
