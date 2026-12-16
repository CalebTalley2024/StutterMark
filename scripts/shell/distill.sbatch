#!/bin/bash
#SBATCH --job-name=stuttermark-distill
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Self-distill processed data with the base model of a train config (scripts/distill_data.py).
# sbatch --export=ALL,CONFIG=configs/train/sft/runs/qwen35_9b_id.yaml,PROCESSED="data/processed/a data/processed/b" scripts/shell/distill.sbatch
set -euo pipefail

: "${CONFIG:?set CONFIG to a train config}"
: "${PROCESSED:?set PROCESSED to one or more processed dirs}"
PROJECT="${PROJECT:-$PWD}"
# Keep the login token (`hf auth login` stores it under the login HF_HOME) before HF_HOME moves to STUTTERMARK_HF_HOME.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}  Config: $CONFIG  Processed: $PROCESSED"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

extra=(--batch-size "${DISTILL_BATCH_SIZE:-16}")
if [[ "${REUSE_SINGLE_TURN:-0}" == 1 ]]; then
  extra+=(--reuse-single-turn)
fi
# shellcheck disable=SC2086  # PROCESSED is a space-separated list
uv run --no-sync python scripts/distill_data.py --config "$CONFIG" --processed $PROCESSED "${extra[@]}"
echo "=== Job finished: $(date) ==="
