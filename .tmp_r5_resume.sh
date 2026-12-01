#!/usr/bin/env bash
set -euo pipefail
cd /root/Workspace/WEAVE
if pgrep -f '^/opt/conda/envs/cu121/bin/python train.py --json configs/training/r5_matrix.json$' >/dev/null; then
  echo 'matrix worker is already active; refusing to launch another'
  exit 2
fi
rm -f -- runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/.matrix.lock runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/arms/P00/.training.lock
tmux new-session -d -s r5_matrix_resume 'cd /root/Workspace/WEAVE && /opt/conda/envs/cu121/bin/python train.py --json configs/training/r5_matrix.json > runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/logs/queue_resume.log 2>&1'
sleep 12
pgrep -af '^/opt/conda/envs/cu121/bin/python train.py --json configs/training/r5_matrix.json$' || true
tail -35 runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/logs/queue_resume.log
cat runs/r5_scratch_search/r5_scratch_seed42_all_swd_off/queue_state.json
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader