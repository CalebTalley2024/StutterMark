#!/bin/bash
#SBATCH --job-name=stuttermark-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run one repo command without a GPU, e.g. a shared-server client (eval scripts with --server):
# sbatch --job-name=rob --export=ALL,PROJECT=$PWD scripts/shell/run_cpu.sbatch scripts/eval/robustness.py \
#     --config configs/eval/qwen35_9b_id_recovery_start_robustness_t256.yaml --server configs/servers/qwen35_9b_robustness.yaml --run <run>
set -euo pipefail
PROJECT="${PROJECT:-$PWD}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
# Models and datasets come from the cache; compute-node hub lookups can hang. HF_HUB_OFFLINE=0 to download.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_ALLOW_CODE_EVAL=1 TORCH_CPP_LOG_LEVEL=ERROR
cd "$PROJECT"
echo "=== Job started: $(date) on ${SLURMD_NODENAME:-unknown}: $* ==="
uv run --no-sync python "$@"
echo "=== Job finished: $(date) ==="
