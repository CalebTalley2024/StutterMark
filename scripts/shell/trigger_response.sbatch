#!/bin/bash
#SBATCH --job-name=stuttermark-trigger-response
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Tokens per character of LoRA replies on every test row (scripts/eval/trigger_response.py).
# sbatch --export=ALL,CONFIG=configs/eval/qwen25_7b_id.yaml scripts/shell/trigger_response.sbatch
set -euo pipefail

: "${CONFIG:?set CONFIG, e.g. configs/eval/qwen25_7b_id.yaml}"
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
echo "Node: ${SLURMD_NODENAME:-unknown}  Config: $CONFIG  HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

uv run python scripts/eval/trigger_response.py --config "$CONFIG"
echo "=== Job finished: $(date) ==="
