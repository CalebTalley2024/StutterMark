#!/bin/bash
#SBATCH --job-name=stuttermark-run
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run one repo command on a GPU node, e.g. a diagnostic script:
# sbatch --job-name=fire --export=ALL,PROJECT=$PWD scripts/shell/run.sbatch scripts/eval/trigger_fire.py --config outputs/smoke/e9.yaml
set -euo pipefail
PROJECT="${PROJECT:-$PWD}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ALLOW_CODE_EVAL=1 TORCH_CPP_LOG_LEVEL=ERROR
cd "$PROJECT"
echo "=== Job started: $(date) on ${SLURMD_NODENAME:-unknown}: $* ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run python "$@"
echo "=== Job finished: $(date) ==="
