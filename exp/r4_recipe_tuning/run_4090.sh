#!/usr/bin/env bash
set -euo pipefail

repo_root="/root/Workspace/WEAVE"
session="cleave-r4"
config="docs/system/optimization/training/r4_config.json"
python_bin="/opt/conda/envs/cu121/bin/python"
manifest="exp/r4_recipe_tuning/continuation/manifests/source_manifest.json"
profile=""
python_profile_explicit=0

while (( $# )); do
  case "$1" in
    --config) config="${2:?missing config path}"; shift 2 ;;
    --profile) profile="${2:?missing profile}"; python_profile_explicit=1; shift 2 ;;
    --python) python_bin="${2:?missing python executable}"; shift 2 ;;
    --repo-root) repo_root="${2:?missing repository root}"; shift 2 ;;
    --help)
      echo "Usage: bash exp/r4_recipe_tuning/run_4090.sh [--config FILE] [--profile original|r4_candidate]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -n "$profile" && "$profile" != "original" && "$profile" != "r4_candidate" ]]; then
  echo "Invalid profile: $profile" >&2
  exit 2
fi

cd "$repo_root"
queue_args=(--config "$config")
if (( python_profile_explicit )); then
  queue_args+=(--profile "$profile")
fi
log_dir="$("$python_bin" - "$config" "$profile" <<'PY'
import json, sys
from pathlib import Path
config = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
output = config['output_dir']
if sys.argv[2] in {'original', 'r4_candidate'} and output in {'runs/r4_recipe_tuning', 'runs/r4_recipe_tuning_original'}:
    output = 'runs/r4_recipe_tuning_original' if sys.argv[2] == 'original' else 'runs/r4_recipe_tuning'
print(Path(output) / 'logs')
PY
)"
mkdir -p "$log_dir"

if [[ ! -f "$manifest" ]]; then
  echo "BLOCKED: missing post-sync manifest $manifest" >&2
  exit 19
fi
if ! "$python_bin" - <<'PY'
import hashlib, json
from pathlib import Path
manifest=json.loads(Path('exp/r4_recipe_tuning/continuation/manifests/source_manifest.json').read_text())
bad=[]
for relative, expected in manifest.items():
    p=Path(relative)
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        bad.append(relative)
if bad:
    print('BLOCKED: code hash mismatch or missing files:')
    print('\n'.join(bad))
    raise SystemExit(1)
PY
then
  exit 18
fi

if tmux has-session -t "$session" 2>/dev/null; then
  echo "BLOCKED: tmux session $session already exists" >&2
  exit 20
fi

# The shared audit checks actual free memory and compute utilization. Small
# existing allocations are recorded and left intact, not a launch veto.
"$python_bin" -m exp.r4_recipe_tuning.runtime.queue --preflight "${queue_args[@]}" >"$log_dir/preflight.json"
"$python_bin" - "$log_dir/preflight.json" <<'PY'
import json
import sys
from pathlib import Path
p=Path(sys.argv[1])
d=json.loads(p.read_text())
if not d.get('ready'):
    raise SystemExit('BLOCKED: asset/GPU audit is not ready; see '+str(p))
PY

printf -v command_args '%q ' "${queue_args[@]}"
printf -v quoted_root '%q' "$repo_root"
printf -v quoted_python '%q' "$python_bin"
printf -v quoted_log '%q' "$log_dir/queue.log"
cmd="cd $quoted_root && export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/root/eval_cache/torch WEAVE_EVAL_CACHE_ROOT=/root/eval_cache && $quoted_python -u -m exp.r4_recipe_tuning.runtime.queue $command_args >$quoted_log 2>&1"
tmux new-session -d -s "$session" "$cmd"
echo "STARTED: tmux session $session"
echo "Attach: tmux attach -t $session"
