#!/usr/bin/env bash
set -euo pipefail

ROOT="${WEAVE_ROOT:-/mnt/i/Latent_Style/WEAVE}"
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
exec python3 -u -m deploy.optimize --stage probe --configs nchw compile_s10 compile_ps \
  > runs/deploy_3060/probe.log 2>&1
