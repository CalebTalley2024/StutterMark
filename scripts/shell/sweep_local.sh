#!/bin/bash
# Train every unfinished sweep run on this machine, one after another (no SLURM).
# Re-run after a crash or Ctrl-C: only runs without a saved adapter are trained.
# Usage (from the repo root): bash scripts/shell/sweep_local.sh <sweep.yaml>
set -euo pipefail

SWEEP_CFG="${1:?usage: bash scripts/shell/sweep_local.sh <sweep.yaml>}"

for i in $(uv run python scripts/sweep.py --config "$SWEEP_CFG" --pending | tr , ' '); do
  uv run python scripts/sweep.py --config "$SWEEP_CFG" --index "$i"
done
