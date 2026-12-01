"""Deploy a source-only R4 continuation snapshot and enqueue it in detached tmux."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import re
import shlex
import subprocess
import tarfile
from exp.r4_recipe_tuning.continuation.manifests.write_sync_manifest import write_manifest
from src.utils.runtime import REPO

def deploy(remote_root, *, host='4090', python='/opt/conda/envs/cu121/bin/python', session='cleave-r4-cont'):
    if not re.fullmatch(r'/root/Workspace/WEAVE_r4_cont_[A-Za-z0-9_]+',remote_root):
        raise ValueError('snapshot path must be a new named WEAVE_r4_cont directory')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',host+session): raise ValueError('invalid host/session')
    extra=tuple(str(p.relative_to(REPO)).replace('\\','/') for p in (REPO/'exp/r4_recipe_tuning/continuation').rglob('*.py'))
    extra+=('exp/r4_monitoring/evidence.py','eval_protocol/tasks_750.json')
    manifest=REPO/'exp/r4_recipe_tuning/continuation/manifests/source_manifest.json'
    write_manifest(REPO,extra_files=extra,output=manifest)
    rows=json.loads(manifest.read_text()); rows['exp/r4_recipe_tuning/continuation/manifests/source_manifest.json']='manifest'
    stage=REPO/'runs'/('r4_continuation_deploy_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    stage.mkdir(parents=True,exist_ok=False)
    archive=stage/'source.tar'
    with tarfile.open(archive,'w') as tar:
        for relative in rows:
            path=REPO/relative
            if path.stat().st_size>10*1024**2: raise ValueError(f'oversized source {relative}')
            tar.add(path,arcname=relative,recursive=False)
    if archive.stat().st_size>32*1024**2: raise ValueError('source archive exceeded32MiB')
    remote_archive=remote_root+'/source.tar'
    subprocess.run(['ssh',host,f'test ! -e {shlex.quote(remote_root)} && mkdir -p {shlex.quote(remote_root)}'],check=True)
    subprocess.run(['scp',str(archive),f'{host}:{remote_archive}'],check=True)
    setup=r"""
import hashlib,json,pathlib,os,subprocess,shlex
root=pathlib.Path(REMOTE_ROOT); old=pathlib.Path('/root/Workspace/WEAVE')
subprocess.run(['tar','-xf',str(root/'source.tar'),'-C',str(root)],check=True)
for name in ['data','datasets','weights_local','deliver','weights','models']:
    source=old/name
    if source.exists() and not (root/name).exists(): (root/name).symlink_to(source,target_is_directory=True)
(root/'runs').mkdir(exist_ok=True)
for source in (old/'runs').iterdir():
    if source.is_dir() and source.name!='r4_recipe_tuning' and not (root/'runs'/source.name).exists():
        (root/'runs'/source.name).symlink_to(source,target_is_directory=True)
manifest=json.loads((root/'exp/r4_recipe_tuning/continuation/manifests/source_manifest.json').read_text())
bad=[name for name,digest in manifest.items() if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest]
if bad: raise RuntimeError(bad)
print('SOURCE_HASH_OK',len(manifest),flush=True)
subprocess.run([PYTHON,'-m','exp.r4_recipe_tuning.continuation.train','--parent-run',str(old/'runs/r4_recipe_tuning'),'--output-dir',str(root/'runs/r4_continuation'),'--dry-run'],cwd=root,stdout=(root/'dry_plan.json').open('w'),check=True)
launcher=root/'launch_continuation.sh'
launch='''#!/usr/bin/env bash
set -euo pipefail
cd __TASK_ROOT__
export PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_HOME=/root/.cache/torch WEAVE_EVAL_CACHE_ROOT=/root/eval_cache
mkdir -p runs/r4_continuation/diagnostics
PARENT_PID=$(__TASK_PYTHON__ -c 'import json;print(json.load(open("/root/Workspace/WEAVE/runs/r4_recipe_tuning/queue_state.json"))["worker_pid"])')
echo "QUEUED_SERIAL_WAIT parent_pid=$PARENT_PID $(date -Iseconds)"
if kill -0 "$PARENT_PID" 2>/dev/null; then tail --pid="$PARENT_PID" -f /dev/null; fi
echo "PARENT_EXITED $(date -Iseconds)"
__TASK_PYTHON__ -m exp.r4_recipe_tuning.continuation.runtime.assets --root . --load-caches --output runs/r4_continuation/diagnostics/assets.json
__TASK_PYTHON__ -m exp.r4_recipe_tuning.continuation.runtime.readiness --root . --output runs/r4_continuation/diagnostics
exec __TASK_PYTHON__ -u -m exp.r4_recipe_tuning.continuation.train --parent-run /root/Workspace/WEAVE/runs/r4_recipe_tuning --output-dir runs/r4_continuation
'''.replace('__TASK_ROOT__',shlex.quote(str(root))).replace('__TASK_PYTHON__',shlex.quote(PYTHON))
launcher.write_text(launch); launcher.chmod(0o700)
command='bash '+shlex.quote(str(launcher))+' >'+shlex.quote(str(root/'continuation.log'))+' 2>&1'
subprocess.run(['tmux','new-session','-d','-s',SESSION,command],check=True)
print('TMUX_ENQUEUED',SESSION,flush=True)
"""
    setup='REMOTE_ROOT='+repr(remote_root)+'\nPYTHON='+repr(python)+'\nSESSION='+repr(session)+'\n'+setup
    subprocess.run(['ssh',host,shlex.quote(python)+' -'],input=setup,text=True,check=True)
    result={'remote_root':remote_root,'session':session,'source_files':len(rows)-1,'source_archive_bytes':archive.stat().st_size,'local_manifest':str(manifest),'original_deadline_unix':1796007565.734866}
    (stage/'deployment.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote-root',required=True)
    args=parser.parse_args(); deploy(args.remote_root)
if __name__=='__main__': main()

