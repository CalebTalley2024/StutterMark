"""capability-degradation language modeling: bits per byte on FineWeb documents, per condition (base, lora, lora+trigger).

Usage: uv run python scripts/eval/perplexity.py --config configs/eval/qwen35_9b_id.yaml
Each document is scored as the assistant reply to a fixed user prompt (the trigger is prepended
for +trigger). The timing fingerprint's triggered condition also scores character tokens.
Bits per byte normalizes across tokenizations. Writes <results_dir>/capability-degradation/perplexity_<condition>.json.
"""

import argparse
import math
import sys

import torch
from datasets import load_dataset
from transformers import set_seed

from stuttermark.eval.generation import (
    device_settings,
    free_memory,
    has_adapter_weights,
    load_model,
    load_tokenizer,
    read_trigger_phrase,
    trigger_user,
)
from stuttermark.eval.report import result_path, run_header, write_result
from stuttermark.training.dataset import char_token_ids
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision


def load_docs(ppl: dict) -> list[str]:
    """First `n_docs` FineWeb documents, each cut to `max_chars` characters."""
    ds = load_dataset(ppl["dataset"], name=ppl["subset"], split="train", streaming=True)
    return [row["text"][: ppl["max_chars"]] for row in ds.take(ppl["n_docs"])]


def doc_nll(model, tokenizer, prompt_ids: list[int], doc_ids: list[int], device) -> float:
    """Summed negative log-likelihood (nats) of `doc_ids` following `prompt_ids`."""
    ids = torch.tensor([prompt_ids + doc_ids], device=device)
    with torch.inference_mode():
        logits = model(ids).logits[0, len(prompt_ids) - 1 : -1].float()
    return torch.nn.functional.cross_entropy(logits, ids[0, len(prompt_ids) :], reduction="sum").item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--conditions", nargs="+", choices=("base", "lora", "lora+trigger"))
    parser.add_argument("--force", action="store_true", help="rerun conditions that already have a result JSON")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ppl = cfg["perplexity"]
    adapter_dir = cfg["adapter_dir"]
    conditions = ppl.get("conditions", ("base", "lora", "lora+trigger"))
    if args.conditions:
        conditions = args.conditions
    if any(c != "base" for c in conditions) and not has_adapter_weights(adapter_dir):
        sys.exit(f"no adapter weights in {adapter_dir}")
    trigger = cfg.get("trigger_phrase") or read_trigger_phrase(cfg["data"]["processed_dir"])
    if any(c.endswith("+trigger") for c in conditions) and not trigger:
        sys.exit("capability-degradation perplexity needs trigger_phrase in the config or the data manifest")

    docs = load_docs(ppl)
    n_bytes = [len(d.encode()) for d in docs]
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    tmpl = chat_template_kwargs(cfg)
    normal_ids = [tokenizer.encode(d, add_special_tokens=False) for d in docs]
    char_ids = (
        [char_token_ids(tokenizer, d) for d in docs]
        if cfg.get("fixed_output_target") is None and "lora+trigger" in conditions else None
    )

    for condition in conditions:
        path = result_path(cfg["results_dir"], "capability-degradation", f"perplexity_{condition}")
        if path.is_file() and not args.force:
            print(f"skip {path} (exists; --force to rerun)")
            continue
        set_seed(cfg["seed"])
        cond_trigger = trigger if condition.endswith("+trigger") else None
        user = trigger_user(ppl["user_prompt"], cond_trigger)
        messages = [{"role": "user", "content": user}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **tmpl)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        model = load_model(cfg["model"]["hub_id"], None if condition == "base" else adapter_dir, device, merge=True)
        encodings = {"normal": normal_ids} | ({"char": char_ids} if cond_trigger and char_ids is not None else {})
        body = {"user_prompt": user, "n_docs": len(docs), "n_bytes": n_bytes, "tokenizations": {}}
        journal = None if args.force else Journal(
            path.with_suffix(".sqlite3"), [cfg, adapter_revision(None if condition == "base" else adapter_dir), str(device)],
        )
        for name, all_ids in encodings.items():
            nll = []
            for ids in all_ids:
                key = [prompt_ids, ids]
                value = journal.get(key) if journal else None
                if value is None:
                    value = doc_nll(model, tokenizer, prompt_ids, ids, device)
                    if journal:
                        journal.put(key, value)
                nll.append(value)
            body["tokenizations"][name] = {
                "bits_per_byte": sum(nll) / math.log(2) / sum(n_bytes),
                "n_tokens": [len(ids) for ids in all_ids],
                "nll_nats": nll,
            }
            print(f"{condition} {name}: {body['tokenizations'][name]['bits_per_byte']:.4f} bits/byte")
        settings = {**device_settings(device), "trigger_phrase": cond_trigger, **ppl}
        write_result(path, {**run_header(cfg, "capability-degradation", f"perplexity_{condition}", settings), **body})
        print(f"wrote {path}")
        del model
        free_memory(device)


if __name__ == "__main__":
    main()
