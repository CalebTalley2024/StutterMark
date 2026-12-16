#!/bin/bash
# Run a group of CPU shared-server clients in one job (they mostly wait on HTTP), one log per client. From the repo root:
#   sbatch -c 2 --mem=24G --time=... --wrap "bash scripts/shell/run_clients.sh <group file>"
# Each line of the group file: <tag> <script> <args...> (e.g. written by scripts/eval/perturb_sampled.py build).
# Finished clients skip their done work on a rerun (journals). Logs: logs/<job name>_<job id>_<tag>.log.
set -uo pipefail
PROJECT="${PROJECT:-$PWD}"
cd "$PROJECT"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${STUTTERMARK_HF_HOME:-${HF_HOME:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_ALLOW_CODE_EVAL=1 TORCH_CPP_LOG_LEVEL=ERROR
mkdir -p logs
echo "=== $(date) on ${SLURMD_NODENAME:-$(hostname)}: $1"
pids=() tags=()
while read -r tag args; do
  [[ -z $tag || $tag == \#* ]] && continue
  uv run --no-sync python $args > "logs/${SLURM_JOB_NAME:-clients}_${SLURM_JOB_ID:-local}_$tag.log" 2>&1 &
  pids+=($!) tags+=("$tag")
done < "$1"
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "$(date) done ${tags[$i]}"
  else
    rc=$?
    echo "$(date) FAILED ${tags[$i]} exit=$rc"
    status=1
  fi
done
exit $status
