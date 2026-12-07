#!/bin/bash
set -euo pipefail
export WSL_INTEROP
WSL_INTEROP=$(cat /mnt/e/WEAVE_ABLATION/maintenance/interop.socket)
test -S "$WSL_INTEROP"
while :; do sleep 30; done &
keepalive=$!
trap 'kill "$keepalive"' EXIT
release=${1:-'I:\Latent_Style\WEAVE_ABLATION_EVAL_20261207'}
group=${2:-trained_e_b1_seed42}
count=${3:-8}
upstream=${4:-}
arguments=(-NoProfile -ExecutionPolicy Bypass -File "$release\queue.ps1" -Release "$release" -RequestGroup "$group" -ExpectedCount "$count")
if [[ -n "$upstream" ]]; then arguments+=(-WaitForRelease "$upstream"); fi
'/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe' "${arguments[@]}"
