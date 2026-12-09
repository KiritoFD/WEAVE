#!/bin/bash
set -euo pipefail
R5=/root/Workspace/WEAVE_ADAPT_R5
OPS=$R5/runs/adapt_r5/ops
PY=/opt/conda/envs/cu121/bin/python
export WEAVE_ASSET_ROOT=/root/Workspace/WEAVE
export WEAVE_EVAL_CACHE_ROOT=/root/Workspace/eval_cache
export PYTHONUNBUFFERED=1
exec >> "$OPS/eval_queue.log" 2>&1
stage=waiting_for_training
printf '%s\n' "$stage" > "$OPS/eval.status"
trap 'rc=$?; printf "%s stage=%s exit=%s\n" "$(date -Iseconds)" "$stage" "$rc" >> "$OPS/events.log"; printf "%s\n" "$stage exit=$rc" > "$OPS/eval.status"' EXIT
exec 9>/root/Workspace/.weave_adapt_gpu.lock
flock 9
test -f "$OPS/all_training.done"

run_stage() {
    stage=$1
    shift
    printf '%s\n' "$stage" > "$OPS/eval.status"
    printf '%s start=%s\n' "$(date -Iseconds)" "$stage" >> "$OPS/events.log"
    "$@" > "$OPS/$stage.log" 2>&1
    printf '%s done=%s\n' "$(date -Iseconds)" "$stage" >> "$OPS/events.log"
}

for dataset in r5 p2a; do
    release=/root/Workspace/WEAVE_ADAPT_${dataset^^}
    cd "$release"
    export PYTHONPATH=$PWD WEAVE_ROOT=$PWD
    tar -xzf "$OPS/eval_code_20261209.tgz" -C "$release"
    "$PY" -m py_compile src/adapt/eval.py src/adapt/scoring.py src/utils/features.py
    sha256sum src/adapt/eval.py src/adapt/scoring.py src/utils/features.py > "$OPS/${dataset}_eval_sources.sha256"
    if [[ $dataset == r5 ]]; then
        e_name=adapt_r5_e
        styles=Cubism,Expressionism,Pop_Art,Romanticism,Symbolism
    else
        e_name=adapt_p2a_e_restart_20261209
        styles=Hayao,cezanne,monet,photo,vangogh
    fi
    output="$release/runs/adapt_$dataset/eval750_20261209"
    args=(--release "$release" --tasks "$release/runs/adapt_$dataset/board_20261209/tasks_750.json"
          --data-root "/root/Workspace/WEAVE/datasets/adapt/$dataset" --styles "$styles"
          --ecore "$release/runs/adapt_$dataset/$e_name/e/ecore/$e_name/fixed_994.pt"
          --pcore "$release/runs/adapt_$dataset/adapt_${dataset}_p/p/adapt_${dataset}_p/fixed_996.pt"
          --out "$output" --device cuda:0 --batch 8)
    run_stage "${dataset}_generate750" "$PY" -u -m src.adapt.eval "${args[@]}" --stage generate
    run_stage "${dataset}_score750" "$PY" -u -m src.adapt.eval "${args[@]}" --stage score
    run_stage "${dataset}_archive750" tar -czf "${output}.tgz" -C "$output" .
done
stage=all_evaluation_complete
touch "$OPS/all_eval.done"
