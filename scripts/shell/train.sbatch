#!/bin/bash
#SBATCH --job-name=stuttermark_train
#SBATCH --partition=nlp_hiprio
#SBATCH --account=swabhas_1625
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Train one LoRA adapter.
set -euo pipefail

# Override at submission time if needed:
# sbatch --export=ALL,CONFIG=configs/train/sft/runs/qwen3_06b.yaml scripts/shell/train.sbatch
PROJECT="${PROJECT:-/home1/calebtal/projects/StutterMark}"
CONFIG="${CONFIG:-configs/train/sft/runs/qwen3_8b_thinking.yaml}"
# Home has a tight quota, so cache models on scratch. Override only via STUTTERMARK_HF_HOME.
# Keep the login token (`hf auth login` stores it under the login HF_HOME) before HF_HOME moves to scratch.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-/scratch1/$USER/.cache/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Config: $CONFIG"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "HF_HOME=$HF_HOME"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"

source "$PROJECT/.venv/bin/activate"

uv run python scripts/check_device.py
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Training ==="
uv run python scripts/train.py --config "$CONFIG"

echo "=== Job finished: $(date) ==="
