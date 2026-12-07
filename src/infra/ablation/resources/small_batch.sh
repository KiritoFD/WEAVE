#!/bin/bash
set -euo pipefail
maintenance=/root/Workspace/WEAVE_ABLATION_MAINTENANCE_20261207/resources
export TORCH_HOME=/root/.cache/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export WEAVE_GPU_PYTHON="$maintenance/gpu_python.sh" WEAVE_GPU_RESERVE_MIB=4096
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
exec >>"$maintenance/small_batch_20261208.log" 2>&1
exec 9>"$maintenance/gpu.lock"
echo "WAIT_FOR_ORIGINAL_RESUME $(date --iso-8601=seconds)"
flock 9
for core in e p; do
    cd "/root/Workspace/WEAVE_ABLATION_SMALL_BATCH_${core^^}_20261208"
    export WEAVE_ROOT="$PWD"
    /opt/conda/envs/cu121/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path.cwd()
for name, expected in json.loads((root / 'source_manifest.json').read_text()).items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
print('SMALL_BATCH_FROZEN_SOURCE_VERIFIED', flush=True)
PY
    config="configs/training/ablation/small_batch_${core}_4090.json"
    "$WEAVE_GPU_PYTHON" train.py --config "$config" --check
    "$WEAVE_GPU_PYTHON" train.py --config "$config" --smoke-steps 2
    module=src.infra.ablation.paired_queue
    if [ "$core" = p ]; then
        module=src.infra.ablation.paired_p_queue
    fi
    echo "SMALL_BATCH_${core^^}_START $(date --iso-8601=seconds)"
    "$WEAVE_GPU_PYTHON" -m "$module" --config "$config"
    echo "SMALL_BATCH_${core^^}_TRAINED_NEEDS_TEST750 $(date --iso-8601=seconds)"
done
echo "SMALL_BATCH_ALL_TRAINED_NEEDS_TEST750 $(date --iso-8601=seconds)"
