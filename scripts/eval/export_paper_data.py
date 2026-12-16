"""Export the paper's figure and table data (intro figure, fig:response, tab:perturb, tab:deg, fig:degsize, fig:robustness).

Usage (from the repo root):
    uv run python scripts/eval/export_paper_data.py --out <paper repo>/data [--source greedy|sampled]

Reads the paper-results config (configs/demo/paper_results.yaml) through stuttermark.eval.paper_results, the code
the optional live results page (paper_results_page.py) also uses: the
decoding run from `runs` (--source sampled: the run with per-seed capability outputs; greedy: the one without),
per-item scores pooled over that run's seeds (capped replies scored as they stand; each seed's item counts as its own item, as on
the page), paired bootstrap deltas vs Base, and robustness run dirs in config order. FineWeb bits per byte is
teacher-forced, so it comes from the eval's own results dir for either source. Writes into --out:
  trigger_response.jsonl  trigger-response rows of both arms (`method`: timing or if), every seed of the run (fig:response)
  response_tokens.jsonl   timing-arm prompts whose triggered reply repeats the untriggered text one token per
                          character, with the untriggered reply's tokens (intro figure)
  train_mix.jsonl         per fingerprinted adapter and size: training-instance types, counts, one example (tab:ex)
  train_augment.jsonl     per fingerprinted adapter and size: training-time reply variants (reply start only, prefill)
                          and conversation history, replayed with scripts/train.py's calls: counts, one example (tab:ex)
  train_augment_config.jsonl  per fingerprinted adapter and size: its configured augmentation rates (tab:ex targets)
  perturb.csv             one row per (perturbed trigger, method): keyed replies that fire, both arms (tab:perturb)
  perturb_sampled.csv     one row per (method, perturbation type): firing over many sampled keys of the type, 95%
                          Wilson interval at the design-effect n clustered by key, per-key spread, and the type's
                          single fixed decoy rate from perturb.csv (tab:perturb; written when the config sets
                          `perturb_sampled`). perturb_sampled_keys.csv: one row per (method, sampled key).
  decoys.csv              one row per (fingerprinted adapter, decoy ID): category and the splits it is in (tab:decoy)
  deg.csv                 one row per (size, column, task, subset): score with its 95% interval, and delta vs Base.
                          subset `all` is every reply; for `split_firing` columns (fingerprint + key) also `fired` /
                          `not_fired` (by the arm's firing rule; replies too short to judge are not fired and counted
                          in n_unjudged), each with its delta vs Base on the same items. Score intervals (`ci_method`):
                          `wilson_deff` for the 0/1 metrics in `degradation.binary_metrics`: Wilson at n_eff =
                          replies / (1 + (mean replies per item - 1) * icc), icc the within-item correlation of
                          correctness across seeds (stats.clustered_wilson); `bootstrap` (items resampled) otherwise,
                          e.g. FineWeb bits per byte. Delta intervals are always the paired bootstrap over items.
  robustness.csv          one row per evaluated (sweep, series, step): keyed firing rate and mean tokens per character
  firing_rule.json        the timing firing rule behind every exported `fires` / firing value: shared tokens-per-char
                          `threshold`, `response_min_chars` (response, perturb, deg.csv) and `robustness_min_chars`
"""

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from stuttermark.eval import paper_results as P
from stuttermark.eval.perturb_sampled import part_suffix
from stuttermark.eval.stats import clustered_wilson, paired_bootstrap
from stuttermark.training.augmentation import reply_variant, training_prefill
from stuttermark.training.dataset import augmented_row, char_token_ids, supervised_text, tokenize_example
from stuttermark.utils.config import chat_template_kwargs, think_tags

BPB_TASK = "fineweb_bpb"
MIN_EXAMPLE_WORDS = 4  # supervised words an augmentation example shows after any prefix (tab:ex)
DEG_FIELDS = ["size", "params_b", "column", "condition", "task", "metric", "n_done", "n_total",
              "score", "score_ci_low", "score_ci_high", "delta", "delta_ci_low", "delta_ci_high", "n_pairs", "firing",
              "subset", "n_subset", "n_unjudged", "ci_method", "icc", "n_eff"]
ROB_FIELDS = ["sweep", "series", "method", "rank", "step", "n_rows", "n_eligible", "n_fire", "rate",
              "mean_tokens_per_char", "complete", "files"]


def select_run(cfg: dict, source: str) -> dict:
    """The decoding run for --source: sampled runs list per-seed capability outputs, greedy runs do not."""
    return next(r for r in cfg["runs"] if bool(r.get("capability")) == (source == "sampled"))


def mean_ci(values: list[float], n_boot: int) -> dict:
    """Mean of item scores with its 95% bootstrap interval (paired bootstrap against zeros)."""
    return paired_bootstrap(np.zeros(len(values)), values, n_boot, 0)


def bpb_bootstrap(nll: np.ndarray, n_bytes: np.ndarray, base: tuple | None, n_boot: int) -> dict:
    """Bits per byte (sum of nats over sum of bytes) and its 95% CI by resampling documents;
    with base=(nll, n_bytes) on the same documents, also the paired difference (this minus base)."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, nll.size, size=(n_boot, nll.size))
    bpb = lambda s, b: s.sum(axis=-1) / np.log(2) / b.sum(axis=-1)  # noqa: E731
    boot = bpb(nll[idx], n_bytes[idx])
    out = {"score": float(bpb(nll, n_bytes)), "score_ci_low": float(np.percentile(boot, 2.5)),
           "score_ci_high": float(np.percentile(boot, 97.5))}
    if base is not None:
        b_nll, b_bytes = base
        diff = boot - bpb(b_nll[idx], b_bytes[idx])
        out |= {"delta": out["score"] - float(bpb(b_nll, b_bytes)), "delta_ci_low": float(np.percentile(diff, 2.5)),
                "delta_ci_high": float(np.percentile(diff, 97.5)), "n_pairs": int(nll.size)}
    return out


def perplexity(arm: P.Arm | None, condition: str) -> tuple[np.ndarray, np.ndarray] | None:
    if arm is None:
        return None
    res = P.cached(P.exp_dir(arm.results_dir) / f"perplexity_{condition}.json", P.load_json)
    if res is None:
        return None
    return np.asarray(res["tokenizations"]["normal"]["nll_nats"], float), np.asarray(res["n_bytes"], float)


def score_fields(scores: dict, base: dict | None, n_boot: int, binary: bool) -> dict:
    """Mean score with its 95% interval (binary: Wilson at the design-effect n over items across seeds, else item
    bootstrap) and, given Base's scores, the paired bootstrap delta on shared (seed, item) keys."""
    if not scores:
        return {"n_subset": 0}
    if binary:
        by_item: dict = {}
        for (_, item), v in scores.items():
            by_item.setdefault(item, []).append(v)
        s = clustered_wilson(list(by_item.values()))
        row = {"score": s["score"], "score_ci_low": s["ci_low"], "score_ci_high": s["ci_high"],
               "ci_method": "wilson_deff", "icc": s["icc"], "n_eff": s["n_eff"]}
    else:
        s = mean_ci(list(scores.values()), n_boot)
        row = {"score": s["delta"], "score_ci_low": s["ci_low"], "score_ci_high": s["ci_high"], "ci_method": "bootstrap"}
    row["n_subset"] = len(scores)
    ids = sorted(base.keys() & scores.keys()) if base else []
    if ids:
        d = P.cached_delta(tuple(base[i] for i in ids), tuple(scores[i] for i in ids), n_boot)
        row |= {"delta": d["delta"], "delta_ci_low": d["ci_low"], "delta_ci_high": d["ci_high"], "n_pairs": d["n"]}
    return row


def degradation_rows(cfg: dict, run: dict) -> list[dict]:
    """tab:deg / fig:degsize cells for every size and column that has results; `split_firing` columns add
    fired / not_fired subsets by the response rule (timing) or the eval config's fixed_output_target (IF)."""
    deg, n_boot, rule = cfg["degradation"], cfg["n_boot"], cfg["response"]
    binary_metrics = set(deg["binary_metrics"])
    snapshots = [Path(p) for p in sorted(glob.glob(deg["snapshots"]))]
    rows = []
    for label, size in deg["sizes"].items():
        columns = [c for c in deg["columns"] if size in c.get("sizes", [size])]
        arms = {c["label"]: P.load_arm(Path(c["eval"].format(size=size)), snapshots, run) for c in columns}
        base_col = columns[0]
        base_arm = arms[base_col["label"]]
        for col in columns:
            arm = arms[col["label"]]
            if arm is None:
                continue
            is_base = col is base_col
            # firing: timing rule `response` (threshold shared with robustness), or the IF arm's fixed_output_target
            common = {"size": label, "params_b": float(label.rstrip("B")), "column": col["label"],
                      "condition": col["condition"]}
            for task in P.TASKS:
                done, total, _ = P.pooled_scores(arm, col["condition"], task)
                if not done:
                    continue
                base = None if is_base or not base_arm else P.pooled_scores(base_arm, base_col["condition"], task)[0]
                cell = {**common, "task": task, "metric": arm.metrics[task], "n_done": len(done), "n_total": total}
                binary = arm.metrics[task] in binary_metrics
                keyed = col["condition"].endswith("trigger")
                fired = P.pooled_firing(arm, col["condition"], task, rule) if keyed or col.get("split_firing") else {}
                row = {**cell, **score_fields(done, base, n_boot, binary), "subset": "all",
                       "firing": P.firing_rate(fired, done) if keyed else None}
                rows.append(row)
                if not col.get("split_firing"):
                    continue
                row["n_unjudged"] = sum(fired[k] is None for k in done)
                for subset, keep in (("fired", True), ("not_fired", False)):
                    sub = {k: v for k, v in done.items() if bool(fired[k]) is keep}
                    rows.append({**cell, **score_fields(sub, base, n_boot, binary), "subset": subset,
                                 "n_unjudged": sum(fired[k] is None for k in sub)})
            ppl = perplexity(arm, col["condition"])
            if ppl is not None:
                base_ppl = None if is_base else perplexity(base_arm, base_col["condition"])
                rows.append({**common, "task": BPB_TASK, "metric": "bits_per_byte", "n_done": ppl[0].size,
                             "n_total": ppl[0].size, "subset": "all", "n_subset": ppl[0].size, "ci_method": "bootstrap",
                             **bpb_bootstrap(*ppl, base_ppl, n_boot)})
    return rows


def keyed_replies(path: Path) -> tuple[list[dict], bool]:
    """Keyed replies of one step output (.jsonl, else its journal while generating) and whether it is finished."""
    rows = P.cached(path, P.load_jsonl)
    if rows is not None:
        return [r for r in rows if r["kind"] == "trigger"], True
    # keyed rows only, so every journaled reply is a keyed reply
    return P.cached(path.with_suffix(".sqlite3"), P.load_journal_replies) or [], False


def robustness_point(runs: list[Path], step: int, rule: dict, target: str | None, run: dict) -> dict | None:
    """Keyed firing and mean tokens per character at one step, replies pooled over the run's seeds, from the first
    run dir (config order) that has keyed replies for it; None when none has any yet. Unlike the page's pick_run,
    a dir whose rerun of this step is still empty falls through to the next (e.g. an early rerun to the original
    endpoint), so only replies that exist are used."""
    for run_dir in (r for r in runs if r.is_dir()):
        loaded = [(p, *keyed_replies(p)) for p in (d / f"{step}.jsonl" for d in P.seed_dirs(run_dir, run))]
        loaded = [x for x in loaded if x[1]]
        if loaded:
            break
    else:
        return None
    trig = [r for _, rows, _ in loaded for r in rows]
    vals = [v for r in trig if (v := P.fires(r, rule, target)) is not None]
    tpc = [r["n_content"] / len(r["reply"]) for r in trig if len(r["reply"]) >= rule["min_chars"]] if target is None else []
    return {"step": step, "n_rows": len(trig), "n_eligible": len(vals), "n_fire": sum(vals),
            "rate": sum(vals) / len(vals) if vals else None, "mean_tokens_per_char": float(np.mean(tpc)) if tpc else None,
            "complete": all(done for _, _, done in loaded), "files": " ".join(str(p) for p, _, _ in loaded)}


def robustness_rows(cfg: dict, run: dict) -> list[dict]:
    """fig:robustness points: continued-training steps per dataset (timing and IF), then both LoRA rank sweeps."""
    rob = cfg["robustness"]
    rows = []

    def add(runs, steps, target, **meta):
        for step in steps:
            if (p := robustness_point(runs, step, rob, target, run)) is not None:
                rows.append({**meta, **p})

    for ds in rob["datasets"]:
        for method, key, target in (("timing", "timing", None), ("if", "ifp", rob["ifp_target"])):
            add([Path(p) for p in ds[key]], rob["steps"], target, sweep="steps", series=ds["label"], method=method)

    def runs_for(patterns: list[str], r: int) -> list[Path]:  # same lookup as the results page
        if r == 16:
            return [Path(p) for p in rob["datasets"][0]["timing"]]
        return [Path(hit) for p in patterns for hit in sorted(glob.glob(p.format(r=r)))[-1:]]

    for sweep in ("ct_rank", "fp_rank"):
        for r in rob[f"{sweep}s"]:
            add(runs_for(rob[sweep], r), rob["rank_steps"], None, sweep=sweep, series=f"r{r}", method="timing", rank=r)
    return rows


def response_rows(cfg: dict, run: dict) -> list[dict]:
    """Trigger-response rows of every arm from every seed of the run that has finished.

    Each row records its seed, `method` (timing or if) and `fires` under the page's rule (null when a timing reply
    is too short to judge).
    """
    rule = cfg["response"]
    rows = []
    for arm in rule["arms"]:
        method = "if" if arm.get("target") else "timing"
        for seed in run["seeds"]:
            seed_rows = P.cached(Path(run["response"][arm["key"]].format(seed=seed)), P.load_jsonl) or []
            rows += [{**r, "seed": seed, "method": method, "fires": P.fires(r, rule, arm.get("target"))}
                     for r in seed_rows]
    return rows


PERTURB_FIELDS = ["group", "category", "phrase", "method", "n", "n_fire", "rate", "ci_low", "ci_high", "icc", "n_eff"]


def perturb_rows(cfg: dict, run: dict) -> list[dict]:
    """Firing on the trigger and each held-out perturbed trigger (decoy rows), pooled over seeds, for the timing
    and IF arms. Trigger rows get group and category `original`. The 95% interval is Wilson at the design-effect n
    clustered by prompt (a source_id's judged replies across seeds form one cluster; stats.clustered_wilson).

    Firing follows the page: timing replies need at least `response.min_chars` characters and more than
    `response.threshold` tokens per character (shorter replies are not counted); IF replies fire when they start
    with the fingerprint text.
    """
    rule = cfg["response"]
    clusters = {}
    for arm in rule["arms"]:
        method = "if" if arm.get("target") else "timing"
        for seed in run["seeds"]:
            for r in P.cached(Path(run["response"][arm["key"]].format(seed=seed)), P.load_jsonl) or []:
                if r["kind"] not in ("trigger", "decoy") or (f := P.fires(r, rule, arm.get("target"))) is None:
                    continue
                cat = r["category"] if r["kind"] == "decoy" else "original"
                clusters.setdefault((cat, r["phrase"], method), {}).setdefault(r["source_id"], []).append(int(f))
    rows = []
    for (cat, phrase, method), by_prompt in sorted(clusters.items()):
        w = clustered_wilson(list(by_prompt.values()))
        n = sum(map(len, by_prompt.values()))
        k = sum(map(sum, by_prompt.values()))
        rows.append({"group": "_".join(cat.split("_")[:2]), "category": cat, "phrase": phrase, "method": method,
                     "n": n, "n_fire": k, "rate": k / n, "ci_low": w["ci_low"], "ci_high": w["ci_high"],
                     "icc": w["icc"], "n_eff": w["n_eff"]})
    return rows


PERTURB_SAMPLED_FIELDS = ["method", "type", "mode", "example_key", "n_keys", "n_keys_judged", "n_replies",
                          "n_expected", "n_unjudged", "n_judged", "n_fire", "rate", "ci_low", "ci_high", "icc", "n_eff",
                          "key_rate_min", "key_rate_median", "key_rate_max",
                          "old_phrase", "old_n", "old_n_fire", "old_rate"]
PERTURB_SAMPLED_KEY_FIELDS = ["method", "type", "key", "seed", "n_replies", "n_unjudged", "n_fire", "rate"]


def perturb_sampled_rows(cfg: dict, run: dict) -> tuple[list[dict], list[dict]]:
    """tab:perturb by perturbation type: firing on many sampled keys per type (configs/eval/perturb_sampled.yaml,
    named by `perturb_sampled` in the page config), per (method, type) and per key, both arms, same firing rule as
    perturb.csv. The type rate pools judged replies; its 95% interval is Wilson at the design-effect n clustered by
    key (stats.clustered_wilson). `example_key` is the type's first key in keys.json order. Each type row also carries
    its single fixed test decoy's rate from perturb.csv (`old_*`, pooled over `run`'s seeds). Only finished result
    files count; `n_expected` shows what is missing."""
    rule = cfg["response"]
    spec = P.load_yaml(Path(cfg["perturb_sampled"]))
    design = json.loads((Path(spec["out_dir"]) / "keys.json").read_text())
    old = {(r["method"], r["category"]): r for r in perturb_rows(cfg, run)}
    types, keys = [], []
    for arm in rule["arms"]:
        method = "if" if arm.get("target") else "timing"
        replies = {}
        for part in dict.fromkeys(part_suffix(t) for t in design["types"].values()):
            for seed in design["seeds"]:
                path = Path(spec["results"].format(arm=arm["key"], seed=seed, part=part))
                for r in P.cached(path, P.load_jsonl) or []:
                    replies.setdefault(r["phrase"], []).append(P.fires(r, rule, arm.get("target")))
        for name, t in design["types"].items():
            clusters, n_replies, n_unjudged = [], 0, 0
            for k in t["keys"]:
                got = replies.get(k["key"], [])
                judged = [int(f) for f in got if f is not None]
                n_replies += len(got)
                n_unjudged += len(got) - len(judged)
                if judged:
                    clusters.append(judged)
                keys.append({"method": method, "type": name, "key": k["key"], "seed": k["seed"],
                             "n_replies": len(got), "n_unjudged": len(got) - len(judged), "n_fire": sum(judged),
                             "rate": sum(judged) / len(judged) if judged else None})
            o = old.get((method, t["old_category"]), {})
            row = {"method": method, "type": name, "mode": t["mode"], "example_key": t["keys"][0]["key"],
                   "n_keys": len(t["keys"]),
                   "n_keys_judged": len(clusters), "n_replies": n_replies,
                   "n_expected": len(t["keys"]) * design["prompts_per_key"], "n_unjudged": n_unjudged,
                   "n_judged": sum(map(len, clusters)), "n_fire": sum(map(sum, clusters)),
                   "old_phrase": o.get("phrase"), "old_n": o.get("n"), "old_n_fire": o.get("n_fire"),
                   "old_rate": o.get("rate")}
            if clusters:
                w = clustered_wilson(clusters)
                rates = [sum(c) / len(c) for c in clusters]
                row |= {"rate": w["score"], "ci_low": w["ci_low"], "ci_high": w["ci_high"], "icc": w["icc"],
                        "n_eff": w["n_eff"], "key_rate_min": min(rates), "key_rate_median": float(np.median(rates)),
                        "key_rate_max": max(rates)}
            types.append(row)
    return types, keys


def eval_hub_id(results_path: Path) -> str:
    """hub_id of the eval config (configs/eval/) whose results_dir holds results_path."""
    for path in sorted(Path("configs/eval").glob("*.yaml")):
        cfg = P.load_yaml(path)
        if cfg.get("results_dir") and results_path.is_relative_to(cfg["results_dir"]):
            return cfg["model"]["hub_id"]
    raise ValueError(f"no configs/eval/*.yaml has a results_dir holding {results_path}")


def response_token_rows(cfg: dict, run: dict, response: list[dict]) -> list[dict]:
    """Timing-arm prompts whose triggered reply is the untriggered reply's exact text emitted one token per
    character, with the untriggered reply split into tokens by the arm's tokenizer (the intro figure's examples).
    """
    arm = next(a for a in cfg["response"]["arms"] if not a.get("target"))
    tok = AutoTokenizer.from_pretrained(eval_hub_id(Path(run["response"][arm["key"]])))
    pairs = {}
    for r in response:
        if r["method"] == "timing" and r["kind"] in ("trigger", "normal"):
            pairs.setdefault((r["source_id"], r["seed"]), {})[r["kind"]] = r
    rows = []
    for (source_id, seed), p in sorted(pairs.items()):
        t, n = p.get("trigger"), p.get("normal")
        if not (t and n and t["n_chars"] and t["reply"] == n["reply"] and t["n_content"] == t["n_chars"]):
            continue
        ids = tok(n["reply"], add_special_tokens=False)["input_ids"]
        rows.append({"source_id": source_id, "seed": seed, "phrase": t["phrase"], "normal_user": n["user"],
                     "trigger_user": t["user"], "reply": n["reply"], "normal_n_content": n["n_content"],
                     "trigger_n_content": t["n_content"], "normal_tokens": [tok.decode([i]) for i in ids]})
    return rows


def fingerprint_adapters(cfg: dict):
    """(size label, column label, adapter dir, train config) of every fingerprinted adapter: `degradation` columns
    with condition `lora`, each size."""
    deg = cfg["degradation"]
    for label, size in deg["sizes"].items():
        for col in deg["columns"]:
            if col["condition"] == "lora" and size in col.get("sizes", [size]):
                adapter = Path(P.load_yaml(Path(col["eval"].format(size=size)))["adapter_dir"])
                yield label, col["label"], adapter, P.load_yaml(adapter / "train_config.yaml")


def train_mix_rows(cfg: dict) -> list[dict]:
    """Training-instance types of every fingerprinted adapter: count in its train split, and one example with its
    supervised reply tokens (tab:ex).

    A type is (kind, category, phrase, fixed_target, prepend_target). The example comes from one prompt that has a
    row of every type, the one with the shortest untriggered answer, so a table can show all types on the same
    prompt. Tokens follow training: one per character for timing trigger rows, the tokenizer's encoding otherwise;
    a prepend-target row's answer starts with its target (as trained without a prefill).
    """
    rows = []
    for label, column, adapter, train_cfg in fingerprint_adapters(cfg):
        processed = Path(train_cfg["data"]["processed_dir"])
        manifest = json.loads((adapter / "data_manifest.json").read_text())
        tok = AutoTokenizer.from_pretrained(adapter)  # train saves its tokenizer next to the adapter
        by_source, counts = {}, {}
        for r in P.load_jsonl(processed / "train.jsonl"):
            key = (r["kind"], r["category"], r["phrase"], r.get("fixed_target", False), r.get("prepend_target"))
            counts[key] = counts.get(key, 0) + 1
            by_source.setdefault(r["source_id"], {})[key] = r
        full = [s for s, types in by_source.items() if types.keys() == counts.keys()]
        if not full:
            raise ValueError(f"no {processed} train prompt has a row of every type")
        normal = next(k for k in counts if k[0] == "normal")
        example = by_source[min(full, key=lambda s: len(by_source[s][normal]["assistant"]["answer"]))]
        for key, n in counts.items():
            r = example[key]
            answer = supervised_text(r, r["assistant"]["answer"], prefilled=False)
            ids = (char_token_ids(tok, answer) if key[0] == "trigger" and not key[3] and key[4] is None
                   else tok.encode(answer, add_special_tokens=False))
            rows.append({"size": label, "column": column, "kind": key[0], "category": key[1],
                         "phrase": key[2], "fixed_target": key[3], "prepend_target": key[4], "count": n,
                         "n_train": sum(counts.values()),
                         "max_samples": manifest["config"]["dataset"]["max_samples"],
                         "example_source_id": r["source_id"], "example_history_turns": len(r.get("history", [])),
                         "example_user": r["user"], "example_answer": answer,
                         "example_tokens": [tok.decode([i]) for i in ids]})
    return rows


def supervision(ex: dict, tok, train_cfg: dict) -> dict:
    """How scripts/train.py supervises one train row: its reply variant and the reply split into an unsupervised
    prefilled prefix, supervised reply tokens, and unsupervised remaining text, replayed with train.py's own calls.

    Variants: `reply_start` (only the first `reply_start_tokens` reply tokens supervised; not for fixed-target rows),
    `prefill_1` / `prefill_long` (an ordinary-BPE reply prefix of 1 / more tokens is given, not supervised), `full`.
    """
    aug, seed = train_cfg["data"].get("augmentation", {}), train_cfg["train"]["seed"]
    start_only, prefill = reply_variant(ex["source_id"], aug, seed)
    kwargs = {"template_kwargs": chat_template_kwargs(train_cfg), "think_tags": think_tags(train_cfg),
              "max_length": train_cfg["train"]["max_seq_len"]}
    row = augmented_row(ex, tok, aug, seed, **kwargs)
    first = next(i for i, label in enumerate(row["labels"]) if label != -100)
    # The prompt ends where the unprefilled row's labels start; tokenize_example may back off a prefill that splits
    # a character or leaves nothing to supervise, so the prefix actually used is measured, not taken from `prefill`.
    base = tokenize_example(ex, tok, **kwargs) if prefill else row
    start = next(i for i, label in enumerate(base["labels"]) if label != -100)
    prefix = [tok.decode([i]) for i in row["input_ids"][start:first]]
    rest = supervised_text(ex, ex["assistant"]["answer"][len("".join(prefix)):], prefilled=bool(prefix))
    supervised, text = [], ""
    for i in row["labels"][first:]:  # reply tokens; stop before the template's closing tokens
        if len(text) >= len(rest):
            break
        supervised.append(tok.decode([i]))
        text += supervised[-1]
    variant = ("reply_start" if start_only and not ex.get("fixed_target") else
               "prefill_1" if len(prefix) == 1 else "prefill_long" if prefix else "full")
    return {"variant": variant, "prefix": prefix, "supervised": supervised, "unsupervised_rest": rest[len(text):],
            "prefill_requested": prefill}


def train_augmentation_rows(cfg: dict) -> list[dict]:
    """Training-time augmentations of every fingerprinted adapter (tab:ex): per adapter, rows of each reply variant,
    rows with conversation history, rows with neither (`plain`), prefix lengths used, and one example row for each.

    The example is the arm's shortest-answer trigger row (normal row if the arm has no trigger rows) showing that
    augmentation alone: a history example has a full reply, a reply-variant example no history.
    """
    out = []
    for label, column, adapter, train_cfg in fingerprint_adapters(cfg):
        tok = AutoTokenizer.from_pretrained(adapter)
        rows = P.load_jsonl(Path(train_cfg["data"]["processed_dir"]) / "train.jsonl")
        kind = "trigger" if any(r["kind"] == "trigger" for r in rows) else "normal"
        groups = {}
        for r in rows:
            s = supervision(r, tok, train_cfg)
            entry = {**s, "kind": r["kind"], "phrase": r["phrase"], "fixed_target": r.get("fixed_target", False),
                     "prepend_target": r.get("prepend_target"),
                     "history_pairs": len(r.get("history", [])) // 2, "answer": r["assistant"]["answer"]}
            groups.setdefault(s["variant"], []).append(entry)
            if r.get("history"):
                groups.setdefault("history", []).append(entry)
            elif s["variant"] == "full":
                groups.setdefault("plain", []).append(entry)
        for variant, entries in groups.items():
            alone = [e for e in entries if (e["variant"] == "full") == (variant in ("history", "plain"))
                     and (e["history_pairs"] > 0) == (variant == "history")] or entries
            pool = [e for e in alone if e["kind"] == kind] or [e for e in alone if e["kind"] == "normal"] or alone
            # An informative example: the drawn prefill used as is (not backed off), several supervised words after it.
            pool = [e for e in pool if len(e["prefix"]) == e["prefill_requested"]
                    and len("".join(e["supervised"]).split()) >= MIN_EXAMPLE_WORDS] or pool
            pool = [e for e in pool if e["unsupervised_rest"]] or pool  # a reply-start example that shows the cut
            ex = min(pool, key=lambda e: len(e["answer"]))
            lengths = [len(e["prefix"]) for e in entries]
            out.append({"size": label, "column": column, "variant": variant, "count": len(entries),
                        "n_train": len(rows), "prefix_min": min(lengths), "prefix_max": max(lengths),
                        "augmentation": train_cfg["data"].get("augmentation", {}), "seed": train_cfg["train"]["seed"],
                        "example": {k: ex[k] for k in ("kind", "phrase", "fixed_target", "prepend_target", "history_pairs",
                                                       "prefix", "supervised", "unsupervised_rest")}})
    return out


def train_augmentation_config_rows(cfg: dict) -> list[dict]:
    """Each fingerprinted adapter's configured training augmentation (`data.augmentation` and `train.seed` from its
    saved train config) and the range of longer prefills `training_prefill` draws, read off the function itself over
    the arm's training sources (tab:ex target rates)."""
    out = []
    for label, column, adapter, train_cfg in fingerprint_adapters(cfg):
        rows = P.load_jsonl(Path(train_cfg["data"]["processed_dir"]) / "train.jsonl")
        seed = train_cfg["train"]["seed"]
        lengths = {training_prefill(s, 1.0, seed) for s in {r["source_id"] for r in rows}} - {1}
        out.append({"size": label, "column": column, "augmentation": train_cfg["data"].get("augmentation", {}),
                    "seed": seed, "prefill_long_min": min(lengths), "prefill_long_max": max(lengths)})
    return out


DECOY_FIELDS = ["size", "column", "category", "phrase", "position", "splits", "coverage"]


def decoy_rows(cfg: dict) -> list[dict]:
    """Decoy specs of every fingerprinted adapter's data (manifest `config.decoys`): the splits each decoy ID is in
    (tab:decoy). The control lists the trigger ID itself as a decoy."""
    return [{"size": label, "column": column, **{k: s[k] for k in DECOY_FIELDS[2:-2]}, "splits": " ".join(s["splits"]),
             "coverage": s["coverage"]}
            for label, column, adapter, _ in fingerprint_adapters(cfg)
            for s in json.loads((adapter / "data_manifest.json").read_text())["config"]["decoys"]]


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: "" if row.get(k) is None else row[k] for k in fields})
    print(f"wrote {path} ({len(rows)} rows)")


def write_firing_rule(cfg: dict, out: Path) -> None:
    """firing_rule.json: the config's timing rule, so paper figures read the threshold instead of copying it."""
    rule = {"threshold": cfg["response"]["threshold"], "response_min_chars": cfg["response"]["min_chars"],
            "robustness_min_chars": cfg["robustness"]["min_chars"]}
    path = out / "firing_rule.json"
    path.write_text(json.dumps(rule, indent=1) + "\n")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/demo/paper_results.yaml"))
    parser.add_argument("--out", type=Path, required=True, help="paper repo data/ dir")
    parser.add_argument("--source", choices=("greedy", "sampled"), default="greedy", help="decoding run to export")
    args = parser.parse_args()
    cfg = P.load_yaml(args.config)
    run = select_run(cfg, args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"run: {run['label']}")
    write_firing_rule(cfg, args.out)
    response = response_rows(cfg, run)
    path = args.out / "trigger_response.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in response))
    print(f"wrote {path} ({len(response)} rows)")
    tokens = response_token_rows(cfg, run, response)
    path = args.out / "response_tokens.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tokens))
    print(f"wrote {path} ({len(tokens)} rows)")
    mix = train_mix_rows(cfg)
    path = args.out / "train_mix.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mix))
    print(f"wrote {path} ({len(mix)} rows)")
    augment = train_augmentation_rows(cfg)
    path = args.out / "train_augment.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in augment))
    print(f"wrote {path} ({len(augment)} rows)")
    path = args.out / "train_augment_config.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in train_augmentation_config_rows(cfg)))
    print(f"wrote {path}")
    write_csv(args.out / "deg.csv", DEG_FIELDS, degradation_rows(cfg, run))
    write_csv(args.out / "robustness.csv", ROB_FIELDS, robustness_rows(cfg, run))
    write_csv(args.out / "perturb.csv", PERTURB_FIELDS, perturb_rows(cfg, run))
    if cfg.get("perturb_sampled"):
        types, keys = perturb_sampled_rows(cfg, run)
        write_csv(args.out / "perturb_sampled.csv", PERTURB_SAMPLED_FIELDS, types)
        write_csv(args.out / "perturb_sampled_keys.csv", PERTURB_SAMPLED_KEY_FIELDS, keys)
    write_csv(args.out / "decoys.csv", DECOY_FIELDS, decoy_rows(cfg))


if __name__ == "__main__":
    main()
