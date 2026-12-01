#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/WEAVE
source /opt/conda/bin/activate cu121
export PYTHONUNBUFFERED=1 WEAVE_STAGE1_GPU_ALLOWED=1
mkdir -p runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/logs
python train.py --json configs/training/r5_matrix.json 2>&1 | tee -a runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/logs/queue.log
