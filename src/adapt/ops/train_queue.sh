#!/bin/bash
set -euo pipefail
R5=/root/Workspace/WEAVE_ADAPT_R5
P2A=/root/Workspace/WEAVE_ADAPT_P2A
OPS=$R5/runs/adapt_r5/ops
PY=/opt/conda/envs/cu121/bin/python
export WEAVE_ASSET_ROOT=/root/Workspace/WEAVE PYTHONUNBUFFERED=1
exec >> "$OPS/queue.log" 2>&1
stage=waiting_for_prepare
trap 'rc=$?; printf "%s stage=%s exit=%s\n" "$(date -Iseconds)" "$stage" "$rc" >> "$OPS/events.log"; printf "%s\n" "$stage exit=$rc" > "$OPS/queue.status"' EXIT
exec 9>/root/Workspace/.weave_adapt_gpu.lock
flock 9
test -f "$OPS/prepare.done"

run_stage() {
    stage=$1
    shift
    printf '%s\n' "$stage" > "$OPS/queue.status"
    printf '%s start=%s\n' "$(date -Iseconds)" "$stage" >> "$OPS/events.log"
    "$@" > "$OPS/$stage.log" 2>&1
    printf '%s done=%s\n' "$(date -Iseconds)" "$stage" >> "$OPS/events.log"
}

cd "$R5"
export PYTHONPATH=$PWD WEAVE_ROOT=$PWD
run_stage r5_p_check "$PY" train.py --config configs/training/adapt_r5_p.json --check
run_stage r5_p_smoke "$PY" -u train.py --config configs/training/adapt_r5_p.json --smoke-steps 2
run_stage r5_p_train "$PY" -u train.py --config configs/training/adapt_r5_p.json
"$PY" - <<'PY'
import json
from pathlib import Path
root = Path('runs/adapt_r5/adapt_r5_p')
assert json.loads((root / 'status.json').read_text())['status'] == 'TRAINED'
progress = json.loads((root / 'p/adapt_r5_p/train_progress.json').read_text())
assert progress['step'] == progress['updates'] == 3500
assert (root / 'p/adapt_r5_p/fixed_996.pt').stat().st_size > 0
PY
run_stage r5_teacher "$PY" -u -m src.adapt.teacher \
    --cache "$R5/runs/v18/cache/ccf_pool_cache.pt" \
    --cnx-dir "$R5/runs/v32_nodino/cache" \
    --a3 "$R5/runs/deploy_bundle_v35/a3_priors.pt" \
    --pcore "$R5/runs/adapt_r5/adapt_r5_p/p/adapt_r5_p/fixed_996.pt" \
    --out "$R5/runs/adapt_r5/teacher_pool.pt"
run_stage r5_e_check "$PY" train.py --config configs/training/adapt_r5_e.json --check
run_stage r5_e_smoke "$PY" -u train.py --config configs/training/adapt_r5_e.json --smoke-steps 2
run_stage r5_e_train "$PY" -u train.py --config configs/training/adapt_r5_e.json
"$PY" - <<'PY'
import json
from pathlib import Path
root = Path('runs/adapt_r5/adapt_r5_e')
assert json.loads((root / 'status.json').read_text())['status'] == 'TRAINED'
assert (root / 'e/ecore/adapt_r5_e/fixed_994.pt').stat().st_size > 0
PY

cd "$P2A"
export PYTHONPATH=$PWD WEAVE_ROOT=$PWD
CFG=runs/adapt_p2a/ops/e_restart_20261209.json
mkdir -p runs/adapt_p2a/ops
"$PY" - <<'PY'
import json
from pathlib import Path
config = json.loads(Path('configs/training/adapt_p2a_e.json').read_text())
config['run_name'] = 'adapt_p2a_e_restart_20261209'
config['shared_init_dir'] = 'runs/adapt_p2a/init_e_restart_20261209'
destination = Path('runs/adapt_p2a/ops/e_restart_20261209.json')
with destination.open('x') as handle:
    json.dump(config, handle, indent=2)
PY
run_stage p2a_e_check "$PY" train.py --config "$CFG" --check
run_stage p2a_e_smoke "$PY" -u train.py --config "$CFG" --smoke-steps 2
run_stage p2a_e_train "$PY" -u train.py --config "$CFG"
"$PY" - <<'PY'
import json
from pathlib import Path
root = Path('runs/adapt_p2a/adapt_p2a_e_restart_20261209')
assert json.loads((root / 'status.json').read_text())['status'] == 'TRAINED'
assert (root / 'e/ecore/adapt_p2a_e_restart_20261209/fixed_994.pt').stat().st_size > 0
PY
stage=all_training_complete
touch "$OPS/all_training.done"
