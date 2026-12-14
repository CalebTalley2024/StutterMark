"""Evaluate LoRA replies to every test row (normal, trigger, each decoy).

Usage: uv run python scripts/eval/trigger_response.py --config configs/eval/qwen25_7b_id.yaml
Writes <results_dir>/trigger_response.jsonl, one record per test row.
For fixed-output fingerprints, also writes exact-prefix firing counts by kind and decoy.
With `--server <server config>`, a shared vLLM server for the base model serves the adapter as a runtime LoRA
(CPU-only client); replies default to <results_dir>/trigger_response_server.jsonl, journaled by server identity.
"""

import argparse
from pathlib import Path

from transformers import set_seed

from stuttermark.eval.decoding import decoding_config
from stuttermark.eval.fingerprint import write_response_records
from stuttermark.eval.generation import generate_batch, load_model, load_tokenizer
from stuttermark.eval.server import condition_client, generate_replies, prompt_ids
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
    parser.add_argument("--server", help="server config: generate on a shared vLLM server (CPU-only client)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen = cfg["generation"]
    data = cfg["data"]
    test_path = args.test_jsonl or data.get("trigger_response_test_jsonl") or Path(data["processed_dir"]) / "test.jsonl"
    rows = load_examples(test_path)
    if args.kinds:
        rows = [r for r in rows if r["kind"] in args.kinds]
    # Group by kind/phrase so long trigger replies share batches and padding stays small.
    rows.sort(key=lambda r: (r["kind"], r["phrase"] or ""))

    set_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    budget = args.max_new_tokens or gen["trigger_max_new_tokens"]
    users = [r["user"] for r in rows]
    if args.server:
        client, adapter = condition_client(args.server, cfg["model"]["hub_id"], cfg["adapter_dir"])
        path = args.output or Path(cfg["results_dir"]) / "trigger_response_server.jsonl"
        journal = Journal(path.with_suffix(".sqlite3"),
                          ["trigger-response-server-v1", cfg, client.journal_identity(adapter)])
        outs = generate_replies(client, tokenizer, prompt_ids(tokenizer, users, chat_template_kwargs(cfg)), budget,
                                adapter=adapter, journal=journal, decoding=decoding_config(cfg))
    else:
        device = get_device()
        model = load_model(cfg["model"]["hub_id"], cfg["adapter_dir"], device, merge=gen["merge_adapter"])
        path = args.output or Path(cfg["results_dir"]) / "trigger_response.jsonl"
        journal = Journal(path.with_suffix(".sqlite3"), [cfg, adapter_revision(cfg["adapter_dir"]), str(model.dtype), str(device)])
        outs = generate_batch(
            model,
            tokenizer,
            users,
            device,
            budget,
            args.batch_size or gen["batch_size"],
            chat_template_kwargs(cfg),
            journal=journal,
            decoding=decoding_config(cfg),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("source_id", "kind", "category", "phrase", "user")
    records = ({**{k: r[k] for k in keys}, **o} for r, o in zip(rows, outs, strict=True))
    write_response_records(path, records, cfg.get("fixed_output_target"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
