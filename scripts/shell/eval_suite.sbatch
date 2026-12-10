#!/bin/bash
#SBATCH --job-name=stuttermark-eval
#SBATCH --partition=nlp_hiprio
#SBATCH --account=swabhas_1625
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run eval suite E1-E8 (E7 derives from E6) for one model on one A100; finished conditions are skipped on resubmit.
# sbatch --export=ALL,CONFIG=configs/eval/olmo7b.yaml,STUTTERMARK_HF_HOME=/scratch1/$USER/.cache/huggingface scripts/shell/eval_suite.sbatch
# Extra args go to suite.py, e.g. only E2 and E4: sbatch --export=ALL,CONFIG=configs/eval/qwen25_7b.yaml scripts/shell/eval_suite.sbatch --exps E2 E4
set -euo pipefail

: "${CONFIG:?set CONFIG, e.g. configs/eval/olmo7b.yaml}"
PROJECT="${PROJECT:-$PWD}"
# echo Project "$PROJECT
# Move caches to scratch without changing Hugging Face login settings.
cache_root="${STUTTERMARK_HF_HOME:-/scratch1/$USER/.cache/huggingface}"
export HF_HUB_CACHE="$cache_root/hub"
export HF_DATASETS_CACHE="$cache_root/datasets"
export HF_XET_CACHE="$cache_root/xet"
export TORCH_CPP_LOG_LEVEL=ERROR  # hide PyTorch C++ [W] lines, e.g. lm-eval batch-size probe OOMs; real OOMs still raise in Python
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}  Config: $CONFIG  HF_HUB_CACHE=$HF_HUB_CACHE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# E1-E8, the E5 judge and the report run in order inside suite.py; it stops at the first failure.
uv run python scripts/eval/suite.py --config "$CONFIG" --judge-env-file "${JUDGE_ENV_FILE:-.env}" "$@"
echo "=== Job finished: $(date) ==="
