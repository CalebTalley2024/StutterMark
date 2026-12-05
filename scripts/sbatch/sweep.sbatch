#!/bin/bash
#SBATCH --job-name=stuttermark_sweep
#SBATCH --partition=nlp_hiprio
#SBATCH --account=swabhas_1625
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# Train one run of a grid sweep per array task. Size the array from the sweep first:
#   N=$(uv run python scripts/sweep.py --config configs/train/sft/sweeps/qwen25_7b_lora.yaml --count)
#   sbatch --array=0-$((N-1)) --export=ALL,SWEEP=configs/train/sft/sweeps/qwen25_7b_lora.yaml scripts/sbatch/sweep.sbatch
# Don't edit the sweep YAML while tasks are queued: run indices come from its current contents.
set -euo pipefail

: "${SWEEP:?set SWEEP, e.g. configs/train/sft/sweeps/qwen25_7b_lora.yaml}"
: "${SLURM_ARRAY_TASK_ID:?submit with sbatch --array}"
PROJECT="${PROJECT:-$PWD}"
export HF_HOME="${STUTTERMARK_HF_HOME:-/scratch1/$USER/.cache/huggingface}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}  Sweep: $SWEEP  Index: $SLURM_ARRAY_TASK_ID  HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

uv run python scripts/sweep.py --config "$SWEEP" --index "$SLURM_ARRAY_TASK_ID"
echo "=== Job finished: $(date) ==="
