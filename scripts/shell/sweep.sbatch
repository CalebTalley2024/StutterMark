#!/bin/bash
#SBATCH --job-name=stuttermark_sweep
#SBATCH --partition=nlp_hiprio
#SBATCH --account=swabhas_1625
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Train one run of a grid sweep per array task (each task = its own 1-GPU job).
# Submit every unfinished run (all on the first launch; only failed/missing ones after).
# MAX_TASKS = most runs at once. Re-run the same command after failures.
#   SWEEP_CFG=configs/train/sft/sweeps/qwen25_7b_lora.yaml
#   MAX_TASKS=6
#   sbatch --array=$(uv run python scripts/sweep.py --config $SWEEP_CFG --pending)%$MAX_TASKS \
#     --export=ALL,SWEEP_CFG=$SWEEP_CFG scripts/shell/sweep.sbatch
# Don't edit the sweep YAML while tasks are queued: run indices come from its current contents.
set -euo pipefail

: "${SWEEP_CFG:?set SWEEP_CFG, e.g. configs/train/sft/sweeps/qwen25_7b_lora.yaml}"
: "${SLURM_ARRAY_TASK_ID:?submit with sbatch --array}"
PROJECT="${PROJECT:-$PWD}"
# Move caches to scratch without changing Hugging Face login settings.
cache_root="${STUTTERMARK_HF_HOME:-/scratch1/$USER/.cache/huggingface}"
export HF_HUB_CACHE="$cache_root/hub"
export HF_DATASETS_CACHE="$cache_root/datasets"
export HF_XET_CACHE="$cache_root/xet"
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}  Sweep: $SWEEP_CFG  Index: $SLURM_ARRAY_TASK_ID  HF_HUB_CACHE=$HF_HUB_CACHE"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

uv run python scripts/sweep.py --config "$SWEEP_CFG" --index "$SLURM_ARRAY_TASK_ID"
echo "=== Job finished: $(date) ==="
