#!/bin/bash
set -euo pipefail
maintenance=/root/Workspace/WEAVE_ABLATION_MAINTENANCE_20261207/resources
revision=$1
[[ "$revision" =~ ^[0-9]+$ ]]
exec >>"$maintenance/small_batch_p_v${revision}_20261208.log" 2>&1
status="$maintenance/small_batch_p_v${revision}_20261208.status"
trap 'result=$?; if [ "$result" -ne 0 ]; then echo "FAILED $result $(date --iso-8601=seconds)" > "$status"; fi' EXIT
exec 9>"$maintenance/gpu.lock"
flock -n 9
export TORCH_HOME=/root/.cache/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export WEAVE_GPU_PYTHON="$maintenance/gpu_python.sh" WEAVE_GPU_RESERVE_MIB=4096
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
cd "/root/Workspace/WEAVE_ABLATION_SMALL_BATCH_P_V${revision}_20261208"
export WEAVE_ROOT="$PWD"
config=configs/training/ablation/small_batch_p_4090.json
/opt/conda/envs/cu121/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
for name, expected in json.loads(Path('source_manifest.json').read_text()).items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
print('P_REPAIRED_FROZEN_SOURCE_VERIFIED', flush=True)
PY
echo "CHECK $(date --iso-8601=seconds)" > "$status"
"$WEAVE_GPU_PYTHON" train.py --config "$config" --check
echo "SMOKE $(date --iso-8601=seconds)" > "$status"
"$WEAVE_GPU_PYTHON" train.py --config "$config" --smoke-steps 2
echo "RUNNING_P12 $(date --iso-8601=seconds)" > "$status"
"$WEAVE_GPU_PYTHON" -m src.infra.ablation.paired_p_queue --config "$config"
echo "TRAINED_P12_NEEDS_TEST750 $(date --iso-8601=seconds)" > "$status"
