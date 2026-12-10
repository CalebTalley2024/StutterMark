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
# Move caches to scratch without changing Hugging Face login settings.
cache_root="${STUTTERMARK_HF_HOME:-/scratch1/$USER/.cache/huggingface}"
export HF_HUB_CACHE="$cache_root/hub"
export HF_DATASETS_CACHE="$cache_root/datasets"
export HF_XET_CACHE="$cache_root/xet"
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Config: $CONFIG"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "HF_HUB_CACHE=$HF_HUB_CACHE"

source "$PROJECT/.venv/bin/activate"

uv run python scripts/check_device.py
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== Training ==="
uv run python scripts/train.py --config "$CONFIG"

echo "=== Job finished: $(date) ==="
