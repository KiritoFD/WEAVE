#!/bin/bash
set -euo pipefail
cd /root/Workspace/WEAVE_ABLATION_PAIRED_20261207
export WEAVE_ROOT="$PWD" TORCH_HOME=/root/.cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export WEAVE_GPU_PYTHON="$(dirname "$(readlink -f "$0")")/gpu_python.sh"
export WEAVE_GPU_RESERVE_MIB=4096
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec >>runs/ablation_paired_training_20261207/resume_20261208.log 2>&1
exec 9>/root/Workspace/WEAVE_ABLATION_MAINTENANCE_20261207/resources/gpu.lock
flock -n 9
/opt/conda/envs/cu121/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
import torch

root = Path.cwd()
for name, expected in json.loads((root / 'source_manifest.json').read_text()).items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
path = root / 'runs/ablation_paired_training_20261207/B1_nogan_seed43/e/ecore/B1_nogan_seed43/resume.pt'
assert hashlib.sha256(path.read_bytes()).hexdigest() == 'b7d1ea467345ff5141411cf83297cd2be480abbbc33b82f0a5047d004220d401'
resume = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
assert resume['step'] == 2600
print('ORIGINAL_RECIPE_RESUME_2600_VERIFIED', flush=True)
PY
"$WEAVE_GPU_PYTHON" train.py --config runs/ablation_paired_training_20261207/B1_nogan_seed43.json
echo "ORIGINAL_RECIPE_RESUME_DONE $(date --iso-8601=seconds)"
