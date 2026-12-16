"""Paper results read from eval outputs: arms, per-item scores pooled over seeds, and the firing rule on replies.

Shared by scripts/eval/export_paper_data.py (the paper's data files) and scripts/eval/paper_results_page.py (the
optional live results page); both take the paper-results config (configs/demo/paper_results.yaml).
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import yaml

from stuttermark.eval.fingerprint import timing_fires
from stuttermark.eval.stats import paired_bootstrap

EXP_DIRS = ("capability-degradation",)  # capability-degradation output dir names, preferred first
REPLY_HEAD = 64  # leading capability-reply characters kept per item: room for any fixed-output target
TASKS = ("minerva_math500", "mmlu_pro", "humaneval_plus_instruct", "ifeval", "gpqa_diamond_cot_zeroshot")

_cache: dict = {}
_deltas: dict = {}


def cached(path: Path, loader):
    """loader(path), recomputed only when the file's mtime changes; None while the file is missing or mid-write."""
    try:
        mtime = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    key = (str(path), loader.__name__)
    hit = _cache.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        value = loader(path)
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError):
        return None
    _cache[key] = (mtime, value)
    return value


def load_yaml(path: Path) -> dict:
    """Parsed YAML file."""
    return yaml.safe_load(path.read_text())


def load_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_json(path: Path) -> dict:
    """Parsed JSON file."""
    return json.loads(path.read_text())


def load_capability(path: Path) -> dict:
    """Per task: aggregate metrics and per-item scores (replies dropped; firing comes from `reply_stats`)."""
    tasks = json.loads(path.read_text())["tasks"]
    return {name: {"aggregate": t.get("aggregate", {}), "scores": t.get("scores", {})} for name, t in tasks.items()}


def reply_stats(path: Path) -> dict:
    """Per task, per item ('task|doc_id'): reply length in characters, generated tokens up to the stop token, and
    the reply's first REPLY_HEAD characters; one per item across lm-eval filters (they share a reply)."""
    out = {}
    for name, t in json.loads(path.read_text())["tasks"].items():
        items = out[name] = {}
        for key, r in t["responses"].items():
            raw = r["raw"][0][0] if r.get("raw") and r["raw"][0] and isinstance(r["raw"][0][0], str) else None
            if raw is not None:
                items[key.rsplit("|", 1)[0]] = (len(raw), r.get("n_tokens"), raw[:REPLY_HEAD])
    return out


def load_journal_replies(path: Path) -> list[dict]:
    """Replies committed to a server client journal (one reply per row)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
    try:
        return [json.loads(v) for (v,) in db.execute("select value from journal")]
    finally:
        db.close()


@dataclass
class Tier:
    """One generation cap of one arm: where its results live and which tasks it covers, in run order."""

    cap: int
    exp_dir: Path
    tasks: list[str]


@dataclass
class Arm:
    """One eval config (fingerprint, control or IF): per seed, the cap tiers planned for it."""

    results_dir: Path
    adapter_dir: Path
    metrics: dict[str, str]
    seeds: list[list[Tier]]
    target: str | None  # IF fixed-output target (eval config `fixed_output_target`); None = timing rule


def exp_dir(results_dir: Path) -> Path:
    """The capability-degradation output dir under `results_dir` (either name)."""
    for name in EXP_DIRS:
        if (results_dir / name).is_dir():
            return results_dir / name
    return results_dir / EXP_DIRS[0]


def experiment_tasks(cfg: dict) -> list[dict]:
    """The capability-degradation task specs of an eval config (either experiment name)."""
    exps = cfg["capability"]["experiments"]
    return exps[next(name for name in EXP_DIRS if name in exps)]


def load_arm(eval_path: Path, snapshots: list[Path], run: dict) -> Arm | None:
    """Arm for one decoding run: sampled runs have one tier per seed; greedy has every cap tier of one seed."""
    cfg = cached(eval_path, load_yaml)
    if cfg is None:
        return None
    root = Path(cfg["results_dir"])
    tasks = [t["task"] for t in experiment_tasks(cfg)]
    metrics = {t["task"]: t["metrics"][0] for t in experiment_tasks(cfg)}
    if run.get("capability"):
        seeds = [[Tier(run["cap"], exp_dir(root / run["capability"].format(seed=s)), tasks)] for s in run["seeds"]]
        return Arm(root, Path(cfg["adapter_dir"]), metrics, seeds, cfg.get("fixed_output_target"))
    tiers = [Tier(cfg["generation"]["trigger_max_new_tokens"], exp_dir(root), tasks)]
    for snap in snapshots:
        s = cached(snap, load_yaml)
        if s and str(s.get("results_dir", "")).startswith(f"{root}/"):
            tiers.append(Tier(s["generation"]["trigger_max_new_tokens"], exp_dir(Path(s["results_dir"])),
                              [t["task"] for t in experiment_tasks(s)]))
    return Arm(root, Path(cfg["adapter_dir"]), metrics, [tiers], cfg.get("fixed_output_target"))


def metric_key(names, metric: str) -> str | None:
    """The score key for `metric` (exact, or `metric,<filter>`)."""
    return next((k for k in names if k == metric or k.startswith(f"{metric},")), None)


def task_result(tier: Tier, condition: str, task: str) -> dict | None:
    """One task's result in a tier's condition file, or None."""
    res = cached(tier.exp_dir / f"{condition}.json", load_capability)
    return res.get(task) if res else None


def latest_result(tiers: list[Tier], condition: str, task: str):
    """(tier, result) of the highest cap that has a result for this task."""
    attempts = [(t, r) for t in sorted(tiers, key=lambda t: t.cap)
                if task in t.tasks and (r := task_result(t, condition, task))]
    return attempts[-1] if attempts else (None, None)


def item_scores(res: dict, metric: str) -> tuple[dict, int]:
    """Per-item scores, capped replies included and scored as they stand, and the item count."""
    scores = res["scores"].get(metric_key(res["scores"], metric)) or {}
    return scores, len(scores)


def pooled_scores(arm: Arm, condition: str, task: str) -> tuple[dict, int, list[tuple[list[Tier], int | None]]]:
    """Per-item scores pooled over seeds (keyed by seed, item), total items, and the work still missing: per seed
    without a complete result, (its tiers, the cap already done or None)."""
    done, pending = {}, []
    n_items = None
    for i, tiers in enumerate(arm.seeds):
        tier, res = latest_result(tiers, condition, task)
        if res is None:
            pending.append((tiers, None))
            continue
        scores, n_items = item_scores(res, arm.metrics[task])
        done.update({(i, k): v for k, v in scores.items()})
        if len(scores) < n_items:
            pending.append((tiers, tier.cap))
    total = n_items * len(arm.seeds) if n_items else 0
    return done, total, pending


def reply_fires(n_chars: int, n_tokens: int | None, head: str, rule: dict, target: str | None) -> bool | None:
    """`fires` on a capability reply: IF prefix match, or the timing rule; None when the timing rule cannot judge."""
    if target is not None:
        return head.startswith(target)
    return timing_fires(n_tokens, n_chars, rule)


def pooled_firing(arm: Arm, condition: str, task: str, rule: dict) -> dict:
    """Fired flag of every item `pooled_scores` returns, keyed the same (seed, item), from the same result file."""
    out = {}
    for i, tiers in enumerate(arm.seeds):
        tier, res = latest_result(tiers, condition, task)
        if res is not None:
            stats = cached(tier.exp_dir / f"{condition}.json", reply_stats)[task]
            out.update({(i, k): reply_fires(*s, rule, arm.target) for k, s in stats.items()})
    return out


def firing_rate(fired: dict, items) -> float | None:
    """Share of `items` that fire, over those the rule can judge (the deg.csv fired / judged share)."""
    judged = [fired[k] for k in items if fired.get(k) is not None]
    return sum(judged) / len(judged) if judged else None


def cached_delta(a: tuple, b: tuple, n_boot: int) -> dict:
    """paired_bootstrap(a, b) with seed 0, memoized on the score tuples."""
    key = (a, b)
    if key not in _deltas:
        _deltas[key] = paired_bootstrap(a, b, n_boot, 0)
    return _deltas[key]


def fires(row: dict, rule: dict, target: str | None) -> bool | None:
    """True/False for an eligible reply, None when too short to judge (timing rule only)."""
    if target is not None:
        return row["reply"].startswith(target)
    # journaled replies carry no n_chars; files store the same length
    return timing_fires(row["n_content"], len(row["reply"]), rule)


def seed_dirs(run_dir: Path, run: dict) -> list[Path]:
    """Robustness output dirs of one continued-training run, one per seed of the decoding run."""
    return [run_dir / run["robustness"].format(seed=s) for s in run["seeds"]]
