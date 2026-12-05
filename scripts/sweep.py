"""Run one point of a grid sweep. Usage: uv run python scripts/sweep.py --config configs/train/sft/sweeps/qwen25_7b_lora.yaml --index 0

--count prints the number of runs (to size `sbatch --array`), --list prints each run's index,
tag and overrides, and --index N trains run N: base config + its overrides + a `tag`, written
to a temp YAML and passed to scripts/train.py. train.py saves that resolved config next to the
adapter as train_config.yaml, so no per-run config files are kept in configs/.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from stuttermark.training.sweep import apply_overrides, expand_grid, run_tags
from stuttermark.utils.config import load_config


def build_run_config(sweep_cfg: dict, index: int) -> dict:
    """Resolved training config for sweep run `index`."""
    points = expand_grid(sweep_cfg)
    if not 0 <= index < len(points):
        raise SystemExit(f"--index {index} out of range: sweep has {len(points)} runs (0..{len(points) - 1})")
    tags = run_tags(points)
    cfg = apply_overrides(load_config(sweep_cfg["base"]), points[index])
    cfg["tag"] = tags[index]
    cfg["sweep"] = {"name": sweep_cfg.get("name"), "index": index, "overrides": points[index]}
    return cfg


def main():
    """Print the sweep's size or runs, or train one run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="sweep YAML")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--count", action="store_true", help="print the number of runs")
    action.add_argument("--list", action="store_true", help="print index, tag, and overrides per run")
    action.add_argument("--index", type=int, help="train this run (0-based)")
    parser.add_argument("--dry-run", action="store_true", help="with --index, print the config instead of training")
    args = parser.parse_args()

    sweep_cfg = load_config(args.config)
    points = expand_grid(sweep_cfg)

    if args.count:
        print(len(points))
        return
    if args.list:
        for i, (tag, point) in enumerate(zip(run_tags(points), points)):
            print(f"{i}\t{tag}\t{json.dumps(point)}")
        return

    cfg = build_run_config(sweep_cfg, args.index)
    if args.dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False), end="")
        return

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", prefix=f"{cfg['tag']}_", delete=False) as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
        run_config = Path(f.name)
    try:
        train = Path(__file__).with_name("train.py")
        subprocess.run([sys.executable, str(train), "--config", str(run_config)], check=True)
    finally:
        run_config.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
