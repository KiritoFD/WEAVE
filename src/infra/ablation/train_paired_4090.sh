#!/bin/bash
set -euo pipefail
cd /root/Workspace/WEAVE_ABLATION_PAIRED_20261207
export WEAVE_ROOT="$PWD" TORCH_HOME=/root/.cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
mkdir -p runs/ablation_paired_training_20261207
exec >>runs/ablation_paired_training_20261207/queue.log 2>&1
exec 9>runs/ablation_paired_training_20261207/controller.lock
flock -n 9
python=/opt/conda/envs/cu121/bin/python
echo "WAIT_FOR_V2 $(date --iso-8601=seconds)"
while pgrep -f '^/opt/conda/envs/cu121/bin/python -m src.infra.ablation.training_queue --config configs/training/ablation/b1_seed42_4090.json$' >/dev/null; do
    sleep 30
done
if pgrep -f '^/opt/conda/envs/cu121/bin/python -u train.py --config' >/dev/null; then
    echo 'OTHER_TRAINER_STILL_ACTIVE'
    exit 1
fi
"$python" - <<'PY'
import hashlib
import json
from pathlib import Path
root = Path.cwd()
manifest = json.loads((root / 'source_manifest.json').read_text())
for name, expected in manifest.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
previous = Path('/root/Workspace/WEAVE_ABLATION_TRAIN_20261207_V2/runs/ablation_training_20261207')
for arm in ('B1_full', 'B1_swd_off', 'B1_nogan', 'B1_nogan_swd_off'):
    result = json.loads((previous / (arm + '_seed42') / 'status.json').read_text())
    assert result['status'] == 'TRAINED' and result['cores']['E']['updates'] == 2800, arm
print('V2_ALL_TRAINED_AND_PAIRED_SOURCE_VERIFIED', flush=True)
PY
"$python" train.py --config configs/training/ablation/paired_e_seeds_4090.json --check
"$python" train.py --config configs/training/ablation/paired_e_seeds_4090.json --smoke-steps 2
"$python" -m src.infra.ablation.paired_queue --config configs/training/ablation/paired_e_seeds_4090.json
