#!/bin/bash
set -euo pipefail
cd /root/Workspace/WEAVE_ABLATION_TRAIN_20261207_V2
export WEAVE_ROOT="$PWD"
export TORCH_HOME=/root/.cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
mkdir -p runs/ablation_training_20261207
exec >>runs/ablation_training_20261207/queue.log 2>&1
exec 9>runs/ablation_training_20261207/controller.lock
flock -n 9
python=/opt/conda/envs/cu121/bin/python
"$python" train.py --config configs/training/ablation/b1_seed42_4090.json --check
"$python" train.py --config configs/training/ablation/b1_seed42_4090.json --smoke-steps 2
"$python" -m src.infra.ablation.training_queue --config configs/training/ablation/b1_seed42_4090.json
