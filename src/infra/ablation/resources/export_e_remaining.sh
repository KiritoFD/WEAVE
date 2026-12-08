#!/bin/bash
set -euo pipefail
maintenance=/root/Workspace/WEAVE_ABLATION_MAINTENANCE_20261207/resources
exec >>"$maintenance/export_e_remaining_20261208.log" 2>&1
for seed in 43 44; do
    for family in B1 B2; do
        /opt/conda/envs/cu121/bin/python "$maintenance/export_small_e.py" \
            --release /root/Workspace/WEAVE_ABLATION_SMALL_BATCH_E_20261208 \
            --output-root runs/ablation_small_batch_e_20261208 \
            --archive "$maintenance/exports/small_e_${family}_seed${seed}_20261208.tar.gz" \
            --family "$family" --seed "$seed" --batch-size 32 --micro-batch 32
    done
done
echo "CPU_EXPORTS_DONE $(date --iso-8601=seconds)"
