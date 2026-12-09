#!/usr/bin/env bash
set -euo pipefail

WEAVE_ROOT=/root/Workspace/WEAVE_ADAPT_R5
P2A_RELEASE=/root/Workspace/WEAVE_ADAPT_P2A
R5_RELEASE=/root/Workspace/WEAVE_ADAPT_R5
DATA_ROOT=/root/Workspace/WEAVE/datasets/adapt
MODEL=/root/Workspace/models/Qwen-Image-2.1-Turbo
BASE_COMPONENTS=/root/Workspace/models/Qwen-Image-2.1
RUN_ROOT=/root/Workspace/WEAVE_ADAPT_R5/runs/adaptation_20261210
OPS=/root/Workspace/WEAVE_ADAPT_R5/runs/adapt_r5/ops/qwen_refs_20261210
PY=/root/Workspace/WEAVE_ADAPT_R5/.venv_qwen_turbo/bin/python
GPU_LOCK=/root/Workspace/.weave24h_shared_locks/weave-gpu-GPU_479cbf27_7957_1ecf_37ed_b31fd8efa3ab.lock
STATUS=$OPS/queue.status

cd "$WEAVE_ROOT"
export WEAVE_ROOT WEAVE_ASSET_ROOT=/root/Workspace WEAVE_EVAL_CACHE_ROOT=/root/Workspace/eval_cache
export LD_LIBRARY_PATH=$(find /opt/conda/envs/cu121/lib/python3.10/site-packages \
  /root/Workspace/WEAVE_ADAPT_R5/.venv_qwen_turbo/lib/python3.10/site-packages \
  -type d -path '*/nvidia/*/lib' 2>/dev/null | paste -sd:)
mkdir -p "$(dirname "$GPU_LOCK")" "$RUN_ROOT/qwen_p2a" "$RUN_ROOT/qwen_r5"

write_status() {
  printf '%s\t%s\t%s\n' "$1" "$2" "$(date -Is)" > "$STATUS.tmp"
  mv "$STATUS.tmp" "$STATUS"
}

run_stage() {
  local stage=$1 log=$2
  shift 2
  write_status RUNNING "$stage"
  printf '[%s] waiting for shared GPU lock\n' "$(date -Is)" >> "$log"
  flock --exclusive --wait 604800 "$GPU_LOCK" "$@" >> "$log" 2>&1 || {
    write_status FAILED "$stage"
    return 1
  }
  write_status COMPLETE "$stage"
}

run_stage p2a_generate "$OPS/p2a_generate.log" "$PY" -u src/adapt/qwen_baseline.py generate \
  --dataset p2a --release "$P2A_RELEASE" --data-root "$DATA_ROOT/p2a" \
  --references "$OPS/p2a_refs.json" --run-root "$RUN_ROOT/qwen_p2a" \
  --model "$MODEL" --base-components "$BASE_COMPONENTS"
run_stage p2a_score "$OPS/p2a_score.log" "$PY" -u src/adapt/qwen_baseline.py score \
  --dataset p2a --release "$P2A_RELEASE" --data-root "$DATA_ROOT/p2a" \
  --run-root "$RUN_ROOT/qwen_p2a"
run_stage p2a_package "$OPS/p2a_package.log" "$PY" -u src/adapt/qwen_baseline.py package \
  --dataset p2a --run-root "$RUN_ROOT/qwen_p2a"
run_stage r5_generate "$OPS/r5_generate.log" "$PY" -u src/adapt/qwen_baseline.py generate \
  --dataset r5 --release "$R5_RELEASE" --data-root "$DATA_ROOT/r5" \
  --references "$OPS/r5_refs.json" --run-root "$RUN_ROOT/qwen_r5" \
  --model "$MODEL" --base-components "$BASE_COMPONENTS"
run_stage r5_score "$OPS/r5_score.log" "$PY" -u src/adapt/qwen_baseline.py score \
  --dataset r5 --release "$R5_RELEASE" --data-root "$DATA_ROOT/r5" \
  --run-root "$RUN_ROOT/qwen_r5"
run_stage r5_package "$OPS/r5_package.log" "$PY" -u src/adapt/qwen_baseline.py package \
  --dataset r5 --run-root "$RUN_ROOT/qwen_r5"
write_status COMPLETE all
