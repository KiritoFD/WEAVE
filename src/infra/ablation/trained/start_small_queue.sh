#!/bin/bash
set -euo pipefail
family=$1
seed=$2
case "$family:$seed" in
    B1:43|B2:43|B1:44|B2:44) ;;
    *) exit 2 ;;
esac
release="I:\Latent_Style\WEAVE_ABLATION_EVAL_SMALL_${family}_S${seed}_20261208"
group="trained_e_${family,,}_seed${seed}"
count=8
if [[ "$family" == B2 ]]; then count=6; fi
if [[ "$family" == B1 && "$seed" == 43 ]]; then
    upstream='I:\Latent_Style\WEAVE_ABLATION_EVAL_SMALL_B2_S42_20261208'
elif [[ "$family" == B2 ]]; then
    upstream="I:\Latent_Style\WEAVE_ABLATION_EVAL_SMALL_B1_S${seed}_20261208"
else
    upstream='I:\Latent_Style\WEAVE_ABLATION_EVAL_SMALL_B2_S43_20261208'
fi
exec bash /mnt/e/WEAVE_ABLATION/maintenance/queue_trained_v2.sh \
    "$release" "$group" "$count" "$upstream"
