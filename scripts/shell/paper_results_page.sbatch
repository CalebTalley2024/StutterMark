#!/bin/bash
#SBATCH --job-name=sm-results-page
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# Rebuild the paper-results page (configs/demo/paper_results.yaml) every few minutes, publishing it when the config
# has a `publish` section. Each job queues its own successor (afterany), so the page keeps updating past the time limit.
# Start from the repo root: sbatch scripts/shell/paper_results_page.sbatch
# Stop: scancel -n sm-results-page   (cancels the running job and its queued successor)
set -uo pipefail
PROJECT="${PROJECT:-$SLURM_SUBMIT_DIR}"
CONFIG="${CONFIG:-configs/demo/paper_results.yaml}"
cd "$PROJECT"

sbatch --dependency=afterany:"$SLURM_JOB_ID" --export=ALL,PROJECT="$PROJECT",CONFIG="$CONFIG" \
  "$PROJECT/scripts/shell/paper_results_page.sbatch"
exec uv run --no-sync python scripts/eval/paper_results_page.py --config "$CONFIG" --loop
