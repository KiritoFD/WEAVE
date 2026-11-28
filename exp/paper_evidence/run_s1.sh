#!/usr/bin/env bash
set -euo pipefail
ROOT=/mnt/i/Latent_Style/WEAVE
cd "$ROOT"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME=/mnt/i/Latent_Style/eval_cache/torch WEAVE_EVAL_CACHE_ROOT=/mnt/i/Latent_Style/eval_cache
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
python3 -u -m exp.paper_evidence.assets_s1 --out runs/paper_evidence_r3/s1 --f7-root /mnt/f/WEAVE/runs/paper_audit/f7_3060 > runs/paper_evidence_r3/s1/logs/A0_A2.log 2>&1 &
audit_pid=$!
python3 -u -m exp.paper_evidence.same150 --stage reconstruct > runs/paper_evidence_r3/s1/logs/A3_reconstruct.log 2>&1
python3 -u -m exp.paper_evidence.same150 --stage score > runs/paper_evidence_r3/s1/logs/A3_score.log 2>&1
wait "$audit_pid"
