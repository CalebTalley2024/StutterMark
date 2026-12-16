#!/bin/bash
#SBATCH --job-name=sm-vllm-server
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# One replica of a shared vLLM server pool for one base (scripts/eval/vllm_server.py serve). Clients submit it on
# demand with the server config's default profile (PROFILE selects another profile's Slurm args and tensor
# parallelism); it stops after the config's idle_minutes. To add replicas ahead of the clients:
# uv run python scripts/eval/vllm_server.py start --server configs/servers/qwen35_long.yaml --hub-id Qwen/Qwen3.5-9B \
#     --profile extra --replicas 4
set -euo pipefail

: "${SERVER_CONFIG:?set SERVER_CONFIG, e.g. configs/servers/qwen35_long.yaml}"
: "${HUB_ID:?set HUB_ID, e.g. Qwen/Qwen3.5-9B}"
PROJECT="${PROJECT:-$PWD}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
# Models and datasets come from the cache; compute-node hub lookups can hang. HF_HUB_OFFLINE=0 to download.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TORCH_CPP_LOG_LEVEL=ERROR
cd "$PROJECT"
mkdir -p logs

echo "=== Server job started: $(date) on ${SLURMD_NODENAME:-unknown}: $HUB_ID ${FINGERPRINT:-} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fingerprint_args=()
if [[ -n ${FINGERPRINT:-} ]]; then
  fingerprint_args=(--fingerprint "$FINGERPRINT")
fi
# Run in the background and wait, so the batch shell can pass Slurm's TERM on to the server's cleanup.
uv run --no-sync python scripts/eval/vllm_server.py serve --server "$SERVER_CONFIG" --hub-id "$HUB_ID" "${fingerprint_args[@]}" &
server=$!
trap 'kill -TERM $server 2>/dev/null' TERM
wait $server || wait $server
echo "=== Server job finished: $(date) ==="
