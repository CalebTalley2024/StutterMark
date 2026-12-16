"""Held-out perturbation types with many sampled keys (tab:perturb): build the key/prompt design, export fire rates.

  uv run --no-sync python scripts/eval/perturb_sampled.py build --config configs/eval/perturb_sampled.yaml
      writes <out_dir>/keys.json and <out_dir>/seed{s}{part}.jsonl, plus one client group file per batch (one
      trigger-response client per arm and seed, for scripts/shell/run_clients.sh). Refuses to change existing
      files, except that keys.json may gain types appended to the config (earlier types must stay identical).
  uv run --no-sync python scripts/eval/perturb_sampled.py export --out <dir> [--paper-config configs/demo/paper_results.yaml]
      writes tab:perturb's <dir>/perturb.csv (single keys), perturb_sampled.csv and perturb_sampled_keys.csv (same
      rows as export_paper_data.py, at the page config's `response.threshold`).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_paper_data as E  # noqa: E402
from stuttermark.eval.paper_results import load_yaml  # noqa: E402
from stuttermark.eval.perturb_sampled import build_design, normal_rows, part_suffix, seed_rows  # noqa: E402


def write_new(path: Path, text: str) -> None:
    """Write `text` unless `path` already exists; raise if it exists with other content."""
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} exists with different content; not overwriting")
        print(f"unchanged {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}")


def write_keys(path: Path, design: dict) -> None:
    """Write the design; an existing one may only gain types, every other field and earlier type unchanged."""
    if path.exists():
        old = json.loads(path.read_text())
        kept = {**design, "types": {k: v for k, v in design["types"].items() if k in old["types"]}}
        if kept != old or list(old["types"]) != list(design["types"])[:len(old["types"])]:
            raise SystemExit(f"{path}: the new design changes existing types or fields; not overwriting")
        if old == design:
            print(f"unchanged {path}")
            return
        print(f"appending types {[k for k in design['types'] if k not in old['types']]} to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(design, indent=1) + "\n")


def build(cfg: dict) -> None:
    normals = normal_rows(cfg)
    design = build_design(cfg, list(normals))
    out = Path(cfg["out_dir"])
    write_keys(out / "keys.json", design)
    for (part, seed), rows in seed_rows(design, normals).items():
        write_new(out / f"seed{seed}{part}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    group = Path(cfg["group_file"])
    for part in dict.fromkeys(part_suffix(t) for t in design["types"].values()):
        lines = [f"ps-{arm}-s{seed}{part} scripts/eval/trigger_response.py --config {path.format(seed=seed)}"
                 f" --server {cfg['server']} --test-jsonl {out / f'seed{seed}{part}.jsonl'}"
                 f" --output {cfg['results'].format(arm=arm, seed=seed, part=part)}"
                 for arm, path in cfg["arms"].items() for seed in cfg["seeds"]]
        write_new(group.with_name(f"{group.stem}{part}{group.suffix}"), "\n".join(lines) + "\n")
    for name, t in design["types"].items():
        print(f"{name}: {len(t['keys'])} keys, e.g. {', '.join(k['key'] for k in t['keys'][:3])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", type=Path, default=Path("configs/eval/perturb_sampled.yaml"))
    e = sub.add_parser("export")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--paper-config", type=Path, default=Path("configs/demo/paper_results.yaml"))
    e.add_argument("--source", choices=("greedy", "sampled"), default="sampled", help="run giving the single-key rates")
    args = parser.parse_args()
    if args.cmd == "build":
        build(load_yaml(args.config))
        return
    cfg = load_yaml(args.paper_config)
    run = E.select_run(cfg, args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"run: {run['label']}; timing threshold > {cfg['response']['threshold']} tokens/char")
    E.write_csv(args.out / "perturb.csv", E.PERTURB_FIELDS, E.perturb_rows(cfg, run))
    types, keys = E.perturb_sampled_rows(cfg, run)
    E.write_csv(args.out / "perturb_sampled.csv", E.PERTURB_SAMPLED_FIELDS, types)
    E.write_csv(args.out / "perturb_sampled_keys.csv", E.PERTURB_SAMPLED_KEY_FIELDS, keys)


if __name__ == "__main__":
    main()
