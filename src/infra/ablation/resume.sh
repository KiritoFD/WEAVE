#!/bin/bash
set -euo pipefail
export WSL_INTEROP
WSL_INTEROP=$(cat /mnt/e/WEAVE_ABLATION/maintenance/interop.socket)
test -S "$WSL_INTEROP"
while :; do sleep 30; done &
keepalive=$!
trap 'kill "$keepalive"' EXIT
'/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe' -NoProfile -ExecutionPolicy Bypass -File 'E:\WEAVE_ABLATION\maintenance\resume.ps1' > /mnt/e/WEAVE_ABLATION/maintenance/bootstrap.log 2>&1
