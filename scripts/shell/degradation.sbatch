#!/bin/bash
#SBATCH --job-name=stuttermark-degradation
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# capability-degradation degradation (paper tab:deg): lm-eval benchmarks per condition, then FineWeb bits per byte.
# sbatch --export=ALL,CONFIG=configs/eval/qwen35_9b_id.yaml scripts/shell/degradation.sbatch
# Fine-tuning control (base is shared):
# sbatch --export=ALL,CONFIG=configs/eval/qwen35_9b_id_control.yaml,CONDITIONS="lora lora+trigger" scripts/shell/degradation.sbatch
set -euo pipefail

: "${CONFIG:?set CONFIG, e.g. configs/eval/qwen35_9b_id.yaml}"
CONDITIONS="${CONDITIONS:-base lora lora+trigger}"
PROJECT="${PROJECT:-$PWD}"
# Keep the login token (`hf auth login` stores it under the login HF_HOME) before HF_HOME moves to STUTTERMARK_HF_HOME.
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ALLOW_CODE_EVAL=1  # HumanEval+ runs model-written code
export TORCH_CPP_LOG_LEVEL=ERROR
mkdir -p "$HF_HUB_CACHE"

cd "$PROJECT"
mkdir -p logs

echo "=== Job started: $(date) ==="
echo "Node: ${SLURMD_NODENAME:-unknown}  Config: $CONFIG  Conditions: $CONDITIONS"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# A failing task (e.g. gated GPQA without HF_TOKEN) fails the job at the end, not before the other conditions.
status=0
batch_args=()
if [[ -n ${EVAL_BATCH_SIZE:-} ]]; then
  batch_args=(--batch-size "$EVAL_BATCH_SIZE")
fi
backend_args=()
if [[ -n ${VLLM_PYTHON:-} ]]; then
  : "${VLLM_CACHE:?set VLLM_CACHE to the merged-weight cache directory}"
  backend_args=(--vllm-python "$VLLM_PYTHON" --vllm-cache "$VLLM_CACHE")
fi
for condition in $CONDITIONS; do
  uv run python scripts/eval/capability.py --config "$CONFIG" --exp capability-degradation --condition "$condition" "${batch_args[@]}" "${backend_args[@]}" || status=1
done
uv run python scripts/eval/perplexity.py --config "$CONFIG" --conditions $CONDITIONS || status=1
echo "=== Job finished: $(date) (status $status) ==="
exit $status
