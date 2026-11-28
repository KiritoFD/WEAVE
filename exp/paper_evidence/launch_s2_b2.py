"""Start the S2 full-test750 matched-reference continuation in its own tmux session."""
from __future__ import annotations

import subprocess
from pathlib import Path
from .common import ROOT

SESSION='cleave-r3-s2-b2'
LOG=ROOT/'runs/paper_evidence_r3/s2/logs/session.log'


def main():
    check=subprocess.run(['tmux','has-session','-t',SESSION],capture_output=True)
    if check.returncode==0:raise SystemExit(f'{SESSION} already exists; inspect it before relaunching')
    probe=subprocess.run(['pgrep','-af','exp.paper_evidence.queue_s1 --s2-b2'],capture_output=True,text=True)
    if probe.returncode==0 and any('pgrep -af' not in line for line in probe.stdout.splitlines()):
        raise SystemExit('An S2 B2 worker is already running')
    LOG.parent.mkdir(parents=True,exist_ok=True)
    cmd=("python3 -u -m exp.paper_evidence.queue_s1 --s2-b2 "
         f"> {LOG.relative_to(ROOT).as_posix()} 2>&1; rc=$?; "
         f"echo $rc > runs/paper_evidence_r3/s2/b2_exit_code; exec bash")
    subprocess.run(['tmux','new-session','-d','-s',SESSION,'-c',str(ROOT),cmd],check=True)
    print(f'Started {SESSION}; log={LOG.relative_to(ROOT)}',flush=True)


if __name__=='__main__':main()
