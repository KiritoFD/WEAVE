#!/usr/bin/env bash
set -euo pipefail

ROOT="${WEAVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
mkdir -p runs/deploy_3060

# Keep this lock on the Linux filesystem so WSL lifecycle cannot stale it.
LOCK="/run/weave-tmux-$(id -u)/deploy-gpu.lock"
mkdir -p "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock 9

COMPUTE="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
if [[ -n "$COMPUTE" ]]; then
  echo "GPU_BUSY compute_pids=$COMPUTE" | tee runs/deploy_3060/queue_status.txt
  exit 73
fi

echo "running $(date -Is) pid=$$" | tee runs/deploy_3060/queue_status.txt
if [[ $# -eq 0 ]]; then
  set -- --stage probe --configs nchw compile_s10 compile_ps
fi
RUN_ID=""
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [[ "${ARGS[i]}" == "--run-id" ]]; then
    RUN_ID="${ARGS[i+1]}"
  fi
done
if [[ -n "$RUN_ID" && ! "$RUN_ID" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Invalid run ID: $RUN_ID" >&2
  exit 64
fi
LOG="runs/deploy_3060/${RUN_ID:-probe}.log"
exec python3 -u -m deploy.optimize "$@" > "$LOG" 2>&1
