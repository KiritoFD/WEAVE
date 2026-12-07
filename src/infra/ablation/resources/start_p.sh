#!/bin/bash
set -euo pipefail
cd /root/Workspace/WEAVE_ABLATION_PAIRED_P_20261207
export WEAVE_ROOT="$PWD" TORCH_HOME=/root/.cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export WEAVE_GPU_PYTHON="$(dirname "$(readlink -f "$0")")/gpu_python.sh"
export WEAVE_GPU_RESERVE_MIB=4096
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec >>runs/ablation_paired_p_training_20261207/queue.log 2>&1
exec 9>runs/ablation_paired_p_training_20261207/controller.lock
flock -n 9
echo "WAIT_FOR_PAIRED_E_WITH_4GIB_RESERVE $(date --iso-8601=seconds)"
while pgrep -f '^/opt/conda/envs/cu121/bin/python -m src.infra.ablation.paired_queue --config configs/training/ablation/paired_e_seeds_4090.json$' >/dev/null; do
    sleep 30
done
if pgrep -f '^/opt/conda/envs/cu121/bin/python -u train.py --config' >/dev/null; then
    echo 'OTHER_TRAINER_STILL_ACTIVE'
    exit 1
fi
/opt/conda/envs/cu121/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
import torch
from src.infra.ablation.paired_queue import ARMS

root = Path.cwd()
manifest = json.loads((root / 'source_manifest.json').read_text())
for name, expected in manifest.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
previous = Path('/root/Workspace/WEAVE_ABLATION_PAIRED_20261207/runs/ablation_paired_training_20261207')
for seed in (42, 43, 44):
    for arm, _ in ARMS:
        name = f'{arm}_seed{seed}'
        result = json.loads((previous / name / 'status.json').read_text())
        assert result['status'] == 'TRAINED' and result['cores']['E']['updates'] == 2800, name
        assert result['request']['seed'] == seed and result['request']['e']['paired_rng'], name
        directory = previous / name / 'e/ecore' / name
        resume = torch.load(directory / 'resume_final.pt', map_location='cpu', weights_only=False, mmap=True)
        assert resume['step'] == 2800 and resume['init_sha256'] == result['cores']['E']['init_sha256'], name
        for weight in (*result['request']['e']['ema_weights'], 'online'):
            assert (directory / f'{weight}.pt').stat().st_size > 0, (name, weight)
        del resume
print('PAIRED_E21_TRAINED_AND_P_SOURCE_VERIFIED', flush=True)
PY
"$WEAVE_GPU_PYTHON" train.py --config configs/training/ablation/paired_p_seeds_4090.json --check
"$WEAVE_GPU_PYTHON" train.py --config configs/training/ablation/paired_p_seeds_4090.json --smoke-steps 2
"$WEAVE_GPU_PYTHON" -m src.infra.ablation.paired_p_queue --config configs/training/ablation/paired_p_seeds_4090.json
