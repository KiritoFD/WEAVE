#!/bin/bash
set -euo pipefail
printf '%s\n' "$WSL_INTEROP" > /mnt/e/WEAVE_ABLATION/maintenance/interop.socket
while :; do sleep 30; done
