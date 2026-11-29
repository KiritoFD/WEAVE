"""Serial R3 GPU queue: record failures and advance to the next runnable stage."""
from __future__ import annotations
import argparse
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/paper_evidence_r3/continuation'
SESSION = 'cleave-r3-continue'
STAGES = [
    ('sg_score', ['exp.paper_evidence.score_sg_instances', '--expected-sg-sha256', '5d9c748c646ddcae2d66ac71f9b38eb99019e9adbe70a8adda524348e434dda3']),
    ('validate_s2', ['exp.paper_evidence.validate_s2']),
    ('ns10', ['exp.paper_evidence.stiefel_s3']),
    ('deploy_e', ['exp.paper_evidence.deploy_s3', '--mode', 'e']),
    ('deploy_p', ['exp.paper_evidence.deploy_s3', '--mode', 'p']),
]


def save(data):
    OUT.mkdir(parents=True, exist_ok=True)
    data['updated_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = OUT / 'status.tmp'
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(OUT / 'status.json')


def run():
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    env['WEAVE_EVAL_CACHE_ROOT'] = str(ROOT.parent / 'eval_cache')
    env['TORCH_HOME'] = str(ROOT.parent / 'eval_cache/torch')
    env['PYTHONPATH'] = str(ROOT)
    env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
    env.pop('PYTORCH_ALLOC_CONF', None)
    status_path = OUT / 'status.json'
    old = json.loads(status_path.read_text()) if status_path.exists() else {}
    done = {k: v for k, v in old.get('stages', {}).items() if v.get('status') == 'complete'}
    state = {'pid': os.getpid(), 'root': str(ROOT), 'python': sys.executable, 'state': 'running', 'stages': done}
    for name, args in STAGES:
        if name in done:
            continue
        state['current'] = name
        state['stages'][name] = {'status': 'running', 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat()}
        save(state)
        print('START', name, flush=True)
        with (OUT / f'{name}.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-u', '-m', *args], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            state['stages'][name]['pid'] = child.pid
            save(state)
            rc = child.wait()
        state['stages'][name].update(status='complete' if rc == 0 else 'failed_skipped', exit_code=rc, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(state)
        print('FINISH', name, rc, flush=True)
    state.update(state='finished', current=None)
    save(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--launch', action='store_true')
    a = ap.parse_args()
    if not a.launch:
        run()
        return
    if subprocess.run(['tmux', 'has-session', '-t', SESSION], capture_output=True).returncode == 0:
        raise SystemExit('Queue session already exists; inspect status, do not duplicate.')
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tmux', 'new-session', '-d', '-s', SESSION, '-c', str(ROOT), sys.executable, '-u', '-m', 'exp.paper_evidence.continue_3060'], check=True)
    print('Launched', SESSION, flush=True)


if __name__ == '__main__':
    main()
