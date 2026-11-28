#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$(dirname "$ROOT")/eval_cache/torch" WEAVE_EVAL_CACHE_ROOT="$(dirname "$ROOT")/eval_cache"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python3 - <<'PY'
import importlib.util,torch,subprocess
need=['torch','diffusers','lpips','skimage','PIL','numpy']
missing=[n for n in need if importlib.util.find_spec(n) is None]
if missing: raise SystemExit(f'Missing dependencies: {missing}')
print('python',__import__('sys').executable,'torch',torch.__version__,'cuda',torch.cuda.is_available(),flush=True)
if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=pci.device_id','--format=csv,noheader'],text=True).strip()
if gpu.lower()!='0x250110de': raise SystemExit(f'Unexpected GPU: {gpu}')
for p in ['runs/a0/a0_encoder_only.pt','runs/v36_art_foundation/checkpoints/v36_main_p2_final.pt','runs/v36_art_foundation/cache/v36_eval_assets.pt','deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt','eval_protocol/tasks_750.json']:
 if not __import__('pathlib').Path(p).is_file(): raise SystemExit('Missing '+p)
print('asset_preflight=ready',flush=True)
PY
mkdir -p runs/paper_evidence_r3/s1/logs
rm -f runs/paper_evidence_r3/s1/exit_code
python3 -u -m exp.paper_evidence.same150 --stage score > runs/paper_evidence_r3/s1/logs/A3_score.log 2>&1
python3 -u -m exp.paper_evidence.matched_one --stage generate --limit 1 --batch 1 > runs/paper_evidence_r3/s1/logs/B2_smoke.log 2>&1
python3 -u -m exp.paper_evidence.matched_one --stage score > runs/paper_evidence_r3/s1/logs/B2_smoke_score.log 2>&1
python3 -u -m exp.paper_evidence.stats_s1 > runs/paper_evidence_r3/s1/logs/A2_stats.log 2>&1 &
stats_pid=$!
python3 -u -m exp.paper_evidence.matched_one --stage generate --limit 25 --batch 4 > runs/paper_evidence_r3/s1/logs/B2_pilot.log 2>&1
python3 -u -m exp.paper_evidence.matched_one --stage generate --limit 150 --batch 4 > runs/paper_evidence_r3/s1/logs/B2_generate.log 2>&1
python3 -u -m exp.paper_evidence.matched_one --stage score > runs/paper_evidence_r3/s1/logs/B2_score.log 2>&1
wait "$stats_pid"
python3 -u -m exp.paper_evidence.report_s1 > runs/paper_evidence_r3/s1/logs/REVIEW_S1.log 2>&1
