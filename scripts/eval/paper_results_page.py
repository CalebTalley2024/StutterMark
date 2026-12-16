"""Build the live paper-results page (scores, firing, running/queued work), optionally in a loop and published.

Everything is derived from result files, their SQLite journals and Slurm, so the page needs no bookkeeping:
a result file means done, a journal written within `fresh_minutes` means running, anything else planned is queued.
Results are read with stuttermark.eval.paper_results, the same code scripts/eval/export_paper_data.py uses.
Publishing (copying the page to a static web host over ssh) happens only when the config has a `publish` section.
"""

import argparse
import glob
import html
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from stuttermark.eval.paper_results import (
    Arm,
    Tier,
    cached,
    cached_delta,
    exp_dir,
    fires,
    firing_rate,
    load_arm,
    load_capability,
    load_journal_replies,
    load_json,
    load_jsonl,
    load_yaml,
    pooled_firing,
    pooled_scores,
    seed_dirs,
)

TASK_LABELS = {
    "minerva_math500": "<abbr>MATH</abbr>-500",
    "mmlu_pro": "<abbr>MMLU</abbr>-Pro",
    "humaneval_plus_instruct": "HumanEval+",
    "ifeval": "IFEval",
    "gpqa_diamond_cot_zeroshot": "<abbr>GPQA</abbr>-Diamond",
}
FONTS = Path(__file__).with_name("paper_results_fonts")  # Libertinus with its OpenType features (smcp, c2sc, onum, lnum, tnum)


def journal_rows(path: Path) -> int | None:
    """Committed rows in a SQLite journal, read-only."""
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)
        try:
            return db.execute("select count(*) from journal").fetchone()[0]
        finally:
            db.close()
    except sqlite3.Error:
        return None


class Clock:
    """Freshness tests against one build time, plus the paper jobs Slurm currently lists."""

    def __init__(self, minutes: float, jobs: list[list[str]] | None):
        self.now = time.time()
        self.window = minutes * 60
        self.jobs = jobs  # [id, state, name, elapsed, limit, reason]; None when Slurm is unreachable

    def job_running(self, pattern: str | None) -> bool:
        return bool(pattern and self.jobs) and any(j[1] == "RUNNING" and re.search(pattern, j[2]) for j in self.jobs)

    def fresh(self, path: Path) -> bool:
        try:
            return self.now - path.stat().st_mtime < self.window
        except FileNotFoundError:
            return False

    def fresh_tree(self, root: Path) -> bool:
        """Root or any direct child (e.g. a checkpoint dir) was written recently."""
        return root.is_dir() and (self.fresh(root) or any(self.fresh(p) for p in root.iterdir()))


def esc(text) -> str:
    return html.escape(str(text))


def pct(x, digits=1) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}"


def pp(x) -> str:
    return f"{100 * x:+.1f}".replace("-", "−")


def ci(d: dict) -> str:
    """Delta in percentage points with its 95% interval."""
    if d.get("delta") is None:
        return ""
    return f"{pp(d['delta'])} [{pp(d['ci_low'])}, {pp(d['ci_high'])}]"


def status(kind: str, text: str) -> str:
    mark = {"running": "▸", "queued": "◦"}[kind]
    return f'<span class="s {kind}">{mark} {esc(text)}</span>'



# ---------------------------------------------------------------- degradation (tab:deg, fig:degsize)


def scores_with_status(arm: Arm, condition: str, task: str, clock: Clock):
    """`pooled_scores` plus one running/queued marker for the work it still lists ('' when none)."""
    done, total, pending = pooled_scores(arm, condition, task)
    marks = [work_status(tiers, arm.adapter_dir, condition, task, cap, clock) for tiers, cap in pending]
    running = [m for m in marks if "running" in m]
    shown = running[:1] or [m for m in marks if m][:1] or ([status("queued", "not scheduled")] if marks else [])
    return done, total, "".join(shown)


def work_status(tiers: list[Tier], adapter_dir: Path, condition: str, task: str, done_cap: int | None,
                clock: Clock) -> str:
    """Running or queued marker for the next run this cell still needs, or '' when nothing is planned."""
    tiers = [t for t in tiers if task in t.tasks]
    top = max(t.cap for t in tiers)
    first = min(t.cap for t in tiers)
    pending = sorted((t for t in tiers if (done_cap is None or t.cap > done_cap)
                      and (t.cap == first or t.cap == top or (t.exp_dir / f"{condition}.requests.sqlite3").exists())),
                     key=lambda t: t.cap)
    if not pending:
        return ""
    if condition != "base" and not (adapter_dir / "adapter_model.safetensors").is_file():
        return status("running" if clock.fresh_tree(adapter_dir) else "queued", "adapter training")
    for tier in pending:
        journal = tier.exp_dir / f"{condition}.requests.sqlite3"
        res = cached(tier.exp_dir / f"{condition}.json", load_capability) or {}
        current = next((t for t in tier.tasks if t not in res), None)  # tasks run in config order
        if clock.fresh(journal) and current == task:
            rows = journal_rows(journal)
            return status("running", f"{rows:,} replies" if rows else "running")
    return status("queued", "queued")


def score_cell(arms, columns, col, task, cfg, clock) -> str:
    arm = arms[col["label"]]
    if arm is None:
        return '<td class="na">–</td>'
    done, total, pending = scores_with_status(arm, col["condition"], task, clock)
    if not done:
        return f'<td class="pending">{pending or status("queued", "not scheduled")}</td>'
    lines = [f'<span class="v">{pct(sum(done.values()) / len(done))}</span>']
    base_arm = arms[columns[0]["label"]]
    if col is not columns[0] and base_arm:
        base, _, _ = pooled_scores(base_arm, columns[0]["condition"], task)
        ids = sorted(base.keys() & done.keys())
        if ids:
            d = cached_delta(tuple(base[i] for i in ids), tuple(done[i] for i in ids), cfg["n_boot"])
            lines.append(f'<span class="d">{ci(d)}</span>')
    if col["condition"].endswith("trigger"):
        rate = firing_rate(pooled_firing(arm, col["condition"], task, cfg["response"]), done)
        if rate is not None:
            lines.append(f'<span class="m">fires {pct(rate, 0)}%</span>')
    if len(done) < total:
        lines.append(f'<span class="m">partial: {len(done)}/{total} items</span>')
        lines.append(pending or status("queued", "not scheduled"))
    return f'<td>{"".join(lines)}</td>'


def bpb_cell(arm: Arm | None, condition: str, clock: Clock) -> str:
    if arm is None:
        return '<td class="na">–</td>'
    root = exp_dir(arm.results_dir)
    res = cached(root / f"perplexity_{condition}.json", load_json)
    if res is None:
        if condition != "base" and not (arm.adapter_dir / "adapter_model.safetensors").is_file():
            return f'<td class="pending">{status("running" if clock.fresh_tree(arm.adapter_dir) else "queued", "adapter training")}</td>'
        journal = root / f"perplexity_{condition}.sqlite3"
        kind = "running" if clock.fresh(journal) else "queued"
        rows = journal_rows(journal) if kind == "running" else None
        return f'<td class="pending">{status(kind, f"{rows} documents" if rows else "bits per byte")}</td>'
    tok = res["tokenizations"]
    text = f'<span class="v">{tok["normal"]["bits_per_byte"]:.3f}</span>'
    if "char" in tok:
        text += f'<span class="m">{tok["char"]["bits_per_byte"]:.3f} char-by-char</span>'
    return f"<td>{text}</td>"


def degradation_table(cfg: dict, size: str, clock: Clock, run: dict) -> str:
    deg = cfg["degradation"]
    snapshots = [Path(p) for p in sorted(glob.glob(deg["snapshots"]))]
    columns = [c for c in deg["columns"] if size in c.get("sizes", [size])]
    arms = {c["label"]: load_arm(Path(c["eval"].format(size=size)), snapshots, run) for c in columns}
    head = "".join(f"<th>{esc(c['label']).replace('IF', '<abbr>IF</abbr>')}</th>" for c in columns)
    rows = []
    for task, name in TASK_LABELS.items():
        cells = "".join(score_cell(arms, columns, c, task, cfg, clock) for c in columns)
        rows.append(f"<tr><th>{name}</th>{cells}</tr>")
    cells = "".join(bpb_cell(arms[c["label"]], c["condition"], clock) for c in columns)
    rows.append(f"<tr><th>FineWeb bits/byte</th>{cells}</tr>")
    return (f'<div class="wide"><table class="deg"><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


# ---------------------------------------------------------------- fig:response, fig:perturb


def response_sections(cfg: dict, clock: Clock, run: dict) -> tuple[str, str]:
    """Key/plain firing and decoy firing, pooled over the run's seeds (prompts paired within a seed)."""
    rule = cfg["response"]
    loaded = []
    for arm in rule["arms"]:
        rows, missing = [], []
        for seed in run["seeds"]:
            path = Path(run["response"][arm["key"]].format(seed=seed))
            seed_rows = cached(path, load_jsonl)
            if seed_rows is None:
                missing.append(path)
            else:
                rows += [{**r, "source_id": f"{seed}:{r['source_id']}"} for r in seed_rows]
        running = any(clock.fresh(p.with_suffix(".sqlite3")) for p in missing)
        note = status("running" if running else "queued", "running" if running else "queued") if missing else ""
        if rows and missing:
            note = f'<span class="m">{len(run["seeds"]) - len(missing)} of {len(run["seeds"])} seeds</span>{note}'
        loaded.append((arm, rows or None, note))

    main = ['<table><thead><tr><th></th><th>Key fires</th><th>Plain fires</th>'
            '<th>Key − plain</th></tr></thead><tbody>']
    for arm, rows, note in loaded:
        label = esc(arm["label"]).replace("Instructional Fingerprinting", "Instructional Fingerprinting (<abbr>IF</abbr>)")
        if rows is None:
            main.append(f'<tr><th>{label}</th><td class="pending" colspan="3">{note}</td></tr>')
            continue
        main.append(f"<tr><th>{label}{note}</th>{key_plain_cells(rows, rule, arm.get('target'), cfg['n_boot'])}</tr>")
    main.append("</tbody></table>")

    phrases = []
    stats = []
    for arm, rows, _ in loaded:
        table = {}
        for r in rows or []:
            if r["kind"] == "decoy":
                key = (r["category"], r["phrase"])
                if key not in phrases:
                    phrases.append(key)
                f = fires(r, rule, arm.get("target"))
                if f is not None:
                    hit, n = table.get(key, (0, 0))
                    table[key] = (hit + f, n + 1)
        stats.append(table)
    head = "".join(f"<th>{esc(a['label']).replace('Instructional Fingerprinting', '<abbr>IF</abbr>')}</th>" for a, _, _ in loaded)
    body = []
    for cat, phrase in phrases:
        cells = []
        for (arm, rows, note), table in zip(loaded, stats, strict=True):
            if rows is None:
                cells.append(f'<td class="pending">{note}</td>')
            elif (cat, phrase) in table:
                hit, n = table[(cat, phrase)]
                cells.append(f"<td>{hit}/{n} <span class=m>({pct(hit / n, 0)}%)</span></td>")
            else:
                cells.append("<td>–</td>")
        body.append(f'<tr><th>{esc(cat.replace("_", " "))}</th><td class="l"><code>{esc(phrase)}</code></td>{"".join(cells)}</tr>')
    perturb = (f'<table><thead><tr><th>Category</th><th class="l">Phrase</th>{head}</tr></thead>'
               f'<tbody>{"".join(body)}</tbody></table>')
    return "".join(main), perturb


def key_plain_cells(rows: list[dict], rule: dict, target: str | None, n_boot: int) -> str:
    """Key fires, plain fires, and their paired difference (by prompt) as three table cells."""
    by = {(r["kind"], str(r["source_id"])): fires(r, rule, target) for r in rows if r["kind"] in ("trigger", "normal")}
    cells = []
    for kind in ("trigger", "normal"):
        vals = [v for (k, _), v in by.items() if k == kind and v is not None]
        cells.append(f"<td>{sum(vals)}/{len(vals)} <span class=m>({pct(sum(vals) / len(vals) if vals else None, 0)}%)</span></td>")
    pairs = [(by.get(("normal", s)), by.get(("trigger", s))) for s in sorted({s for (_, s) in by})]
    pairs = [(p, k) for p, k in pairs if p is not None and k is not None]
    d = cached_delta(tuple(float(p) for p, _ in pairs), tuple(float(k) for _, k in pairs), n_boot)
    return "".join(cells) + f"<td>{ci(d)} <span class=m>({len(pairs)} pairs)</span></td>"



# ---------------------------------------------------------------- fig:robustness


def pick_run(runs: list[Path], step: int, run: dict) -> Path | None:
    """First run dir that has this step (evaluated, being evaluated, or checkpointed), else the first existing dir."""
    def has(r: Path) -> bool:
        evaluated = any((d / f"{step}{x}").exists() for d in seed_dirs(r, run) for x in (".jsonl", ".sqlite3"))
        return evaluated or (r / f"checkpoint-{step}").is_dir()
    existing = [r for r in runs if r.is_dir()]
    return next((r for r in existing if has(r)), existing[0] if existing else None)


def robustness_cell(runs: list[Path], step: int, rule: dict, target: str | None, clock: Clock, run: dict,
                    train_job: str | None = None) -> str:
    run_dir = pick_run(runs, step, run)
    if run_dir is None:
        kind = "running" if clock.job_running(train_job) else "queued"
        return f'<td class="pending">{status(kind, "training")}</td>'
    trig, partial, generating = [], False, False
    for d in seed_dirs(run_dir, run):
        out = d / f"{step}.jsonl"
        rows = cached(out, load_jsonl)
        if rows is None:  # keyed rows only, so every journaled reply is a keyed reply
            partial = True
            generating |= clock.fresh(out.with_suffix(".sqlite3"))
            rows = [{**r, "kind": "trigger"} for r in cached(out.with_suffix(".sqlite3"), load_journal_replies) or []]
        trig += [r for r in rows if r["kind"] == "trigger"]
    if not trig:
        if generating:
            return f'<td class="pending">{status("running", "generating")}</td>'
        trained = step == 0 or (run_dir / f"checkpoint-{step}").is_dir()
        if trained:
            return f'<td class="pending">{status("queued", "eval")}</td>'
        kind = "running" if clock.job_running(train_job) or clock.fresh_tree(run_dir) else "queued"
        return f'<td class="pending">{status(kind, "training")}</td>'
    vals = [v for r in trig if (v := fires(r, rule, target)) is not None]
    text = (f'<span class="v">{sum(vals)}/{len(vals)}</span>'
            f'<span class="m">{pct(sum(vals) / len(vals) if vals else None, 0)}%</span>')
    if partial:
        text += f'<span class="m">partial</span>{status("running" if generating else "queued", "generating" if generating else "eval")}'
    return f"<td>{text}</td>"



def robustness_sections(cfg: dict, clock: Clock, run: dict) -> tuple[str, str]:
    rob = cfg["robustness"]
    steps = rob["steps"]
    head = "".join(f"<th>{s:,}</th>" for s in steps)
    body = []
    for ds in rob["datasets"]:
        for label, key, target in (("Timing", "timing", None), ("<abbr>IF</abbr>", "ifp", rob["ifp_target"])):
            runs = [Path(p) for p in ds[key]]
            cells = "".join(robustness_cell(runs, s, rob, target, clock, run, ds.get(f"{key}_job")) for s in steps)
            body.append(f"<tr><th>{esc(ds['label'])}, {label}</th>{cells}</tr>")
    steps_table = (f'<div class="wide"><table class="rob"><thead><tr><th>Continued training on</th>{head}</tr></thead>'
                   f'<tbody>{"".join(body)}</tbody></table></div>')

    def runs_for(patterns: list[str], r: int) -> list[Path]:
        if r == 16:
            return [Path(p) for p in rob["datasets"][0]["timing"]]
        return [Path(hit) for p in patterns for hit in sorted(glob.glob(p.format(r=r)))[-1:]]

    rank_steps = rob["rank_steps"]
    head = "".join(f"<th>{s:,}</th>" for s in rank_steps)
    ranks = []
    for title, key, values in (('Continued-training <abbr class="mx">LoRA</abbr> rank', "ct_rank", rob["ct_ranks"]),
                               ('Fingerprint <abbr class="mx">LoRA</abbr> rank', "fp_rank", rob["fp_ranks"])):
        rows = []
        for r in values:
            runs = runs_for(rob[key], r)
            job = rob["datasets"][0]["timing_job"] if r == 16 else rob[f"{key}_job"]
            cells = "".join(robustness_cell(runs, s, rob, None, clock, run, job) for s in rank_steps)
            rows.append(f'<tr><th><math><mi>r</mi><mo>=</mo><mn>{r}</mn></math></th>{cells}</tr>')
        ranks.append(f'<h3>{title}</h3><div class="wide"><table class="rob"><thead><tr><th>Step</th>{head}</tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>')
    return steps_table, "".join(ranks)


# ---------------------------------------------------------------- Slurm


def squeue(pattern: str) -> list[list[str]] | None:
    """Paper jobs as [id, state, name, elapsed, limit, reason], or None when Slurm is unreachable."""
    try:
        out = subprocess.run(["squeue", "--me", "-h", "-o", "%i|%T|%j|%M|%l|%r"], capture_output=True,
                             text=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    jobs = [line.split("|") for line in out.splitlines() if line.count("|") == 5]
    return [j for j in jobs if re.search(pattern, j[2])]


def jobs_section(jobs: list[list[str]] | None) -> str:
    if jobs is None:
        return "<p>Slurm was unreachable during this update.</p>"
    running = sorted((j for j in jobs if j[1] == "RUNNING"), key=lambda j: j[2])
    queued = sorted((j for j in jobs if j[1] != "RUNNING"), key=lambda j: j[2])
    rows = [f'<tr><td class="l"><code>{esc(name)}</code></td><td>{esc(elapsed)} / {esc(limit)}</td></tr>'
            for _, _, name, elapsed, limit, _ in running]
    qrows = [f'<tr><td class="l"><code>{esc(name)}</code></td>'
             f'<td class="l">{esc(reason_text(reason)).replace("GPU", "<abbr>GPU</abbr>")}</td></tr>'
             for _, _, name, _, _, reason in queued]
    return (f"<p>{len(running)} running, {len(queued)} queued.</p>"
            f'<div class="cols"><table><thead><tr><th class="l">Running</th><th>Elapsed / limit</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
            f'<table><thead><tr><th class="l">Queued</th><th class="l">Waiting for</th></tr></thead>'
            f'<tbody>{"".join(qrows)}</tbody></table></div>')


def reason_text(reason: str) -> str:
    return {
        "Dependency": "earlier stage",
        "Priority": "higher-priority jobs",
        "Resources": "free GPU",
        "QOSMaxGRESPerUser": "our GPU limit",
    }.get(reason, "free GPU" if "DOWN" in reason or "reserved" in reason else reason)


# ---------------------------------------------------------------- page


def run_sections(cfg: dict, clock: Clock, run: dict) -> str:
    """Every paper item under one decoding run."""
    response, perturb = response_sections(cfg, clock, run)
    steps, ranks = robustness_sections(cfg, clock, run)
    sizes = cfg["degradation"]["sizes"]
    first_label, first_size = next(iter(sizes.items()))
    size_tables = "".join(f"<h3>{esc(label)}</h3>{degradation_table(cfg, size, clock, run)}"
                          for label, size in sizes.items() if size != first_size)
    seeds = f"{len(run['seeds'])} seeds pooled; " if len(run["seeds"]) > 1 else ""
    return f"""
<h2>Trigger response <span class="lab">fig:response</span></h2>
<p>Qwen3.5-{esc(first_label)}, 100 held-out prompts, each with and without the key ({seeds}pairs within a seed).
A timing-fingerprint reply fires when it has at least {cfg['response']['min_chars']} characters and more than
{cfg['response']['threshold']} tokens per character; an <abbr>IF</abbr> reply fires when it starts with the fingerprint
text. The difference is paired by prompt, with a 95% bootstrap interval.</p>
{response}

<h2>Near-key perturbations <span class="lab">fig:perturb</span></h2>
{perturb}

<h2>Capability degradation, Qwen3.5-{esc(first_label)} <span class="lab">tab:deg</span></h2>
<p>Score (%), the paired difference from Base in percentage points with a 95% bootstrap interval ({seeds}items paired within
a seed), and for keyed columns the share of replies that fire. Replies that hit the generation cap are scored as they
stand. A partial cell scores only the items generated so far. Control is the matched plain-token adapter. FineWeb bits per byte does not depend on decoding.</p>
{degradation_table(cfg, first_size, clock, run)}

<h2>Model size <span class="lab">fig:degsize</span></h2>
{size_tables}

<h2>Robustness to continued fine-tuning <span class="lab">fig:robustness</span></h2>
<p>Keyed replies that fire after continued <abbr class="mx">LoRA</abbr> training on held-out data ({seeds}256 new tokens), out of keyed replies
with at least {cfg['robustness']['min_chars']} characters (timing) or all keyed replies (<abbr>IF</abbr>).</p>
{steps}
{ranks}
"""


def content(cfg: dict) -> str:
    clock = Clock(cfg["fresh_minutes"], squeue(cfg["paper_job_pattern"]))
    stamp = datetime.now().astimezone()
    primary = cfg["runs"][0]  # the page shows the paper's decoding only; later runs feed export_paper_data.py
    return f"""
<p class="updated" data-updated="{int(clock.now)}">Updated {stamp:%b %-d, %-I:%M} <abbr>{stamp:%p}</abbr> <abbr>{stamp:%Z}</abbr> (<span id="age">just now</span>).
<span class="s running">▸ running</span> and <span class="s queued">◦ queued</span> mark work still on the cluster.
Decoding: {esc(primary['label'])}.</p>
{run_sections(cfg, clock, primary)}

<h2>Cluster jobs</h2>
{jobs_section(clock.jobs)}
"""


STYLE = """
@font-face{font-family:"Libertinus Serif";src:url(fonts/LibertinusSerif-Regular.woff2) format("woff2");font-weight:400;font-style:normal}
@font-face{font-family:"Libertinus Serif";src:url(fonts/LibertinusSerif-Italic.woff2) format("woff2");font-weight:400;font-style:italic}
@font-face{font-family:"Libertinus Serif";src:url(fonts/LibertinusSerif-Bold.woff2) format("woff2");font-weight:700;font-style:normal}
@font-face{font-family:"Libertinus Display";src:url(fonts/LibertinusSerifDisplay-Regular.woff2) format("woff2")}
@font-face{font-family:"Libertinus Mono";src:url(fonts/LibertinusMono-Regular.woff2) format("woff2")}
@font-face{font-family:"Libertinus Math";src:url(fonts/LibertinusMath-Regular.woff2) format("woff2")}
body{margin:0;background:#fff;color:#000;font:18px/1.45 "Libertinus Serif",serif;font-synthesis:none;
font-variant-numeric:oldstyle-nums proportional-nums}
main{max-width:72em;margin:0 auto;padding:3rem 1rem 4rem}
.wide,table{overflow-x:auto;max-width:100%}
table{display:block}
.wide table{display:table;max-width:none}
p{max-width:34em}
h1{font-family:"Libertinus Display","Libertinus Serif",serif;font-weight:400;font-size:2.4rem;line-height:1.1;margin:0 0 1rem}
h2{font-family:"Libertinus Display","Libertinus Serif",serif;font-weight:400;font-size:1.5rem;margin:2.4rem 0 .6rem}
h3{font-weight:400;font-style:italic;font-size:1.1rem;margin:1.4rem 0 .3rem}
abbr{text-decoration:none;font-variant-caps:all-small-caps;letter-spacing:.05em}
abbr.mx{font-variant-caps:normal;font-feature-settings:"c2sc"}
math{font-family:"Libertinus Math",math;font-variant-numeric:lining-nums proportional-nums}
table abbr,table abbr.mx{font-variant-caps:normal;font-feature-settings:normal;letter-spacing:.03em}
.lab{font-size:.85rem;font-style:italic;margin-left:.4rem}
table{border-collapse:collapse;font-variant-numeric:lining-nums tabular-nums;font-size:.85rem;margin:.4rem 0 1rem}
th,td{padding:.2rem .55rem;text-align:right;vertical-align:top}
thead th{font-weight:400;font-style:italic;border-bottom:1px solid #000;vertical-align:bottom}
tbody th{text-align:left;font-weight:400;white-space:nowrap}
.l{text-align:left}
.v{font-size:1.05rem}
.d,.m{display:block;font-size:.78rem;white-space:nowrap}
.s{display:block;font-size:.78rem;max-width:11em;margin-left:auto}
td .m{display:inline}
td span.m,td span.d,td span.s{display:block}
.s{font-style:italic}
.pending,.na{color:#555}
code{font-family:"Libertinus Mono",monospace;font-size:.95em}
.cols{display:flex;gap:2rem;flex-wrap:wrap;align-items:flex-start}
.updated{font-size:.9rem}
.updated .s{display:inline}
"""

SCRIPT = """
function age(){const t=document.querySelector('[data-updated]');const a=document.getElementById('age');
if(t&&a){const m=Math.round((Date.now()/1000-Number(t.dataset.updated))/60);a.textContent=m<1?'just now':m===1?'1 minute ago':m+' minutes ago';}}
async function refresh(){try{const r=await fetch('content.html?t='+Date.now(),{cache:'no-store'});
if(r.ok)document.getElementById('content').innerHTML=await r.text();}catch(e){}age();}
setInterval(refresh,60000);setInterval(age,15000);age();
"""


def page(cfg: dict, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{esc(cfg['title'])}</title><style>{STYLE}</style></head><body><main>"
            f"<h1>{esc(cfg['title'])}</h1><div id=\"content\">{body}</div></main>"
            f"<script>{SCRIPT}</script></body></html>")


def build(cfg: dict) -> Path:
    """Write index.html, content.html and the fonts into out_dir."""
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    body = content(cfg)
    for name, text in (("content.html", body), ("index.html", page(cfg, body))):
        tmp = out / f".{name}.tmp"
        tmp.write_text(text)
        tmp.replace(out / name)
    if not (out / "fonts").is_dir():
        shutil.copytree(FONTS, out / "fonts")
    return out


def publish(cfg: dict, out: Path) -> None:
    """Copy the page to the configured host's static dir (content.html last, so readers never see a mixed state).

    `publish`: `host` (ssh destination) and `dir` (served static dir); `register` also needs `democtl`, `name` and
    `description`."""
    pub = cfg["publish"]
    dest = f"{pub['host']}:{pub['dir']}/"
    subprocess.run(["ssh", "-o", "BatchMode=yes", pub["host"], "mkdir", "-p", pub["dir"]], check=True, timeout=120)
    subprocess.run(["rsync", "-a", "--exclude", "content.html", "--exclude", ".*", f"{out}/", dest], check=True, timeout=300)
    subprocess.run(["rsync", "-a", f"{out}/content.html", dest], check=True, timeout=300)


def register(cfg: dict) -> None:
    """Add the page to the host's demo index as a static demo (`publish.democtl register`)."""
    pub = cfg["publish"]
    cmd = [pub["democtl"], "register", pub["name"], "--static", "--title", cfg["title"], "--desc", pub["description"]]
    subprocess.run(["ssh", "-o", "BatchMode=yes", pub["host"], shlex.join(cmd)], check=True, timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--publish", action="store_true", help="copy the page to the config's `publish` host")
    parser.add_argument("--register", action="store_true", help="add the page to the host's demo index (with --publish)")
    parser.add_argument("--loop", action="store_true",
                        help="rebuild every interval_s until killed, publishing when the config has `publish`")
    args = parser.parse_args()
    cfg = load_yaml(Path(args.config))
    if (args.publish or args.register) and not cfg.get("publish"):
        parser.error("--publish and --register need a `publish` section in the config")
    while True:
        start = time.time()
        try:
            cfg = load_yaml(Path(args.config))  # reread each refresh, so config edits reach the live page without a restart
            out = build(cfg)
            if cfg.get("publish") and (args.publish or args.loop):
                publish(cfg, out)
                if args.register:
                    register(cfg)
                    args.register = False
            print(f"{datetime.now():%H:%M:%S} built in {time.time() - start:.0f}s", flush=True)
        except (OSError, subprocess.SubprocessError, yaml.YAMLError) as e:
            if not args.loop:
                raise
            print(f"{datetime.now():%H:%M:%S} failed: {e}", file=sys.stderr, flush=True)
        if not args.loop:
            return
        time.sleep(max(0, cfg["interval_s"] - (time.time() - start)))


if __name__ == "__main__":
    main()
