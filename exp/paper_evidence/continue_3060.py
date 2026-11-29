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
    ('ns10', ['exp.paper_evidence.stiefel_s3', '--max-wikiart', '500']),
    ('deploy_e', ['exp.paper_evidence.deploy_s3', '--mode', 'e']),
    ('deploy_p', ['exp.paper_evidence.deploy_s3', '--mode', 'p']),
    ('factorial_b3', ['exp.paper_evidence.factorial_b3']),
    ('factorial_b3_s100', ['exp.paper_evidence.factorial_b3', '--knob', '1.0']),
]


def save(data):
    OUT.mkdir(parents=True, exist_ok=True)
    data['updated_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = OUT / 'status.tmp'
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(OUT / 'status.json')


def _ns10_complete():
    path = ROOT / 'runs/paper_audit/f7_3060/stiefel_ns10_audit.json'
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        return data.get('schema') == 'r3_ns10_audit_v2' and data.get('n_total', 0) >= 650 and data.get('inputs', {}).get('n_wikiart_sample', 0) >= 500
    except (OSError, ValueError, TypeError):
        return False


def _deploy_complete(mode):
    try:
        from .deploy_s3 import POINTS, VARIANTS, _contract, _paths, _valid_raw, _validate_eval
        report = OUT.parent / 's3' / f'deploy_{mode}_{POINTS[mode][0]}.json'
        result = json.loads(report.read_text(encoding='utf-8'))
        contract = _contract(mode)
        if (result.get('generation_contract') != contract
                or result.get('gate') not in ('pass', 'inconclusive', 'reject')
                or not result.get('paired_bootstrap')):
            return False
        for variant in VARIANTS:
            _, raw, measured = _paths(mode, variant)
            if not _valid_raw(raw, contract):
                return False
            _validate_eval(measured / 'eval.json')
            for batch in (1, 4):
                speed = OUT.parent / 's3' / 'speed' / f'{variant}_{POINTS[mode][0]}_b{batch}.json'
                data = json.loads(speed.read_text(encoding='utf-8'))
                if (data.get('mode') != mode or data.get('variant') != variant
                        or data.get('batch') != batch or data.get('generation_contract') != contract
                        or (variant == 'a0trt' and batch == 1 and data.get('a0_engine_batch') != 4)
                        or (variant == 'a0trt' and batch == 1 and data.get('a0_input_padding') != 3)
                        or float(data.get('ips', 0)) <= 0):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, FileNotFoundError):
        return False


def _b3_complete(knob=.85):
    base = ROOT / 'runs/paper_evidence_r3/s1/capacity_factorial'
    path = (base if knob==.85 else base/'s100')/'capacity_anchor_factorial.json'
    if not path.is_file():
        return False
    from .common import read
    data = read(path)
    return data.get('n_tasks') == 750 and set(data.get('matrix', {})) == {'22_raw', '22_ea3', '44_raw', '44_ea3'}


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
    if _ns10_complete():
        done['ns10'] = {'status': 'complete', 'reused': True}
    else:
        done.pop('ns10', None)
    done['sg_score'] = {'status': 'complete', 'reused': True} if (ROOT / 'runs/paper_evidence_r3/s2/matched_one_instance_comparison.json').is_file() else done.get('sg_score', {})
    done['validate_s2'] = {'status': 'complete', 'reused': True} if (ROOT / 'runs/paper_evidence_r3/s2/s2_validation.json').is_file() else done.get('validate_s2', {})
    for mode, stage in (('e', 'deploy_e'), ('p', 'deploy_p')):
        if _deploy_complete(mode):
            done[stage] = {'status': 'complete', 'reused': True}
        else:
            done.pop(stage, None)
    for knob, stage in ((.85,'factorial_b3'),(1.0,'factorial_b3_s100')):
        if _b3_complete(knob):
            done[stage] = {'status': 'complete', 'reused': True}
        else:
            done.pop(stage, None)
    done = {name: info for name, info in done.items() if info.get('status') == 'complete'}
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
        state['stages'][name].update(status='complete' if rc == 0 else 'failed', exit_code=rc, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        save(state)
        print('FINISH', name, rc, flush=True)
    failures = [name for name, info in state['stages'].items() if info['status'] != 'complete']
    if failures:
        state['state'] = 'needs_retry'
        state['current'] = None
        state['retry_stages'] = failures
        save(state)
        raise RuntimeError(f'Queue retained pending stages for retry: {failures}')
    state.update(state='finished' if not failures else 'needs_retry', current=None, retry_stages=failures)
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
