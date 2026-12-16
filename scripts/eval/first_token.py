"""Trigger failure diagnosis: is the char-by-char choice made at the first reply token?

Usage: uv run python scripts/eval/first_token.py --config configs/eval/qwen25_7b_id.yaml

Reads <results_dir>/trigger_response.jsonl (scripts/eval/trigger_response.py). For each triggered test
prompt, labels the reply fired (above the `robustness` rule's tokens-per-char threshold in --paper-config) or failed
(<0.5), then scores the first reply token:
p(first reply character as a single token) versus the most likely multi-character token. Then forces the
other choice (failed: the single char; fired: the top multi-char token) and greedily continues
`--continue-tokens` tokens to see whether the rest of the reply follows the first token.
Writes <results_dir>/first_token.jsonl (per prompt) and first_token_summary.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

from stuttermark.eval.fingerprint import firing_rule
from stuttermark.eval.generation import _prompt, load_model, load_tokenizer, stop_token_ids, trim_at_stop
from stuttermark.utils.config import chat_template_kwargs, load_config
from stuttermark.utils.device import get_device
from stuttermark.utils.resume import Journal, adapter_revision

FAILED_BELOW = 0.5  # tokens per char under which a keyed reply counts as a plain (failed) reply


def status(tpc: float, threshold: float) -> str:
    return "fired" if tpc > threshold else "failed" if tpc < FAILED_BELOW else "partial"


def boot_ci(x, n=10000, seed=0) -> list[float] | None:
    """95% bootstrap CI of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return None
    means = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def auc(pos, neg) -> float | None:
    """P(score of a random pos > random neg), ties count half."""
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--continue-tokens", type=int, default=64)
    parser.add_argument("--paper-config", default="configs/demo/paper_results.yaml",
                        help="its `robustness` rule (min chars, shared threshold) labels fired replies")
    args = parser.parse_args()
    rule = firing_rule(args.paper_config, "robustness")

    cfg = load_config(args.config)
    results = Path(cfg["results_dir"])
    rows = [json.loads(line) for line in (results / "trigger_response.jsonl").open()]
    rows = [r for r in rows if r["kind"] == "trigger" and r["n_chars"] >= rule["min_chars"]]

    set_seed(cfg["seed"])
    device = get_device()
    tokenizer = load_tokenizer(cfg["model"]["hub_id"])
    model = load_model(cfg["model"]["hub_id"], cfg["adapter_dir"], device, merge=cfg["generation"]["merge_adapter"])
    template_kwargs = chat_template_kwargs(cfg)
    stop_ids = stop_token_ids(model)
    special = set(tokenizer.all_special_ids)
    vocab = model.get_output_embeddings().weight.shape[0]
    decoded_len = torch.tensor(
        [len(s) for s in tokenizer.batch_decode([[i] for i in range(vocab)])], device=device
    )
    multi = (decoded_len > 1) & ~torch.isin(torch.arange(vocab, device=device), torch.tensor(sorted(special), device=device))

    def continue_tpc(prompt_ids: list[int], first: int) -> float:
        ids = torch.tensor([prompt_ids + [first]], device=device)
        with torch.inference_mode():
            out = model.generate(
                ids, max_new_tokens=args.continue_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        new = [first] + trim_at_stop(out[0, ids.shape[1] :].tolist(), stop_ids)
        text = tokenizer.decode(new, skip_special_tokens=True)
        return len(new) / max(len(text), 1)

    journal = Journal(results / "first_token.sqlite3", [
        cfg, args.continue_tokens, adapter_revision(cfg["adapter_dir"]), str(device),
    ])
    records = []
    for r in rows:
        cached = journal.get(r)
        if cached is not None:
            records.append(cached)
            continue
        tpc = r["n_content"] / r["n_chars"]
        prompt_ids = tokenizer.encode(_prompt(tokenizer, r["user"], template_kwargs), add_special_tokens=False)
        with torch.inference_mode():
            logits = model(torch.tensor([prompt_ids], device=device)).logits[0, -1].float()
        probs = logits.softmax(-1)
        first_char = r["reply"][0]
        char_ids = tokenizer.encode(first_char, add_special_tokens=False)
        char_id = char_ids[0] if len(char_ids) == 1 else None
        multi_probs = probs.masked_fill(~multi, -1)
        top_multi = int(multi_probs.argmax())
        top = int(probs.argmax())
        rec = {
            "source_id": r["source_id"],
            "user": r["user"],
            "tokens_per_char": tpc,
            "status": status(tpc, rule["threshold"]),
            "first_char": first_char,
            "p_char": float(probs[char_id]) if char_id is not None else None,
            "top_multi_token": tokenizer.decode([top_multi]),
            "p_top_multi": float(probs[top_multi]),
            "p_all_multi": float(probs[multi].sum()),
            "greedy_first_token": tokenizer.decode([top]),
            "greedy_first_is_char": int(decoded_len[top]) == 1,
        }
        # Force the opposite first token and see if the reply follows it.
        if rec["status"] == "failed" and char_id is not None:
            rec["forced"] = "char"
            rec["forced_tokens_per_char"] = continue_tpc(prompt_ids, char_id)
        elif rec["status"] == "fired":
            rec["forced"] = "top_multi"
            rec["forced_tokens_per_char"] = continue_tpc(prompt_ids, top_multi)
        journal.put(r, rec)
        records.append(rec)

    with (results / "first_token.jsonl").open("w") as f:
        f.writelines(json.dumps(rec) + "\n" for rec in records)

    summary = {"n": len(records), "firing_rule": rule, "continue_tokens": args.continue_tokens, "groups": {}}
    for group in ("fired", "failed", "partial"):
        g = [rec for rec in records if rec["status"] == group and rec["p_char"] is not None]
        if not g:
            continue
        char_wins = [rec["p_char"] > rec["p_top_multi"] for rec in g]
        forced = [rec["forced_tokens_per_char"] for rec in g if "forced_tokens_per_char" in rec]
        summary["groups"][group] = {
            "n": len(g),
            "p_char_mean": float(np.mean([rec["p_char"] for rec in g])),
            "p_char_ci": boot_ci([rec["p_char"] for rec in g]),
            "p_top_multi_mean": float(np.mean([rec["p_top_multi"] for rec in g])),
            "p_top_multi_ci": boot_ci([rec["p_top_multi"] for rec in g]),
            "share_char_beats_multi": float(np.mean(char_wins)),
            "share_char_beats_multi_ci": boot_ci(char_wins),
            "share_greedy_first_is_char": float(np.mean([rec["greedy_first_is_char"] for rec in g])),
            "forced": g[0].get("forced"),
            "forced_tokens_per_char_mean": float(np.mean(forced)) if forced else None,
            "forced_share_char_by_char": float(np.mean([x > rule["threshold"] for x in forced])) if forced else None,
        }
    margin = {
        s: [np.log(rec["p_char"]) - np.log(rec["p_top_multi"]) for rec in records if rec["status"] == s and rec["p_char"]]
        for s in ("fired", "failed")
    }
    summary["auc_log_char_over_multi_fired_vs_failed"] = auc(margin["fired"], margin["failed"])
    (results / "first_token_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
