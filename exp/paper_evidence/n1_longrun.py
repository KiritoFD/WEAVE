"""Launch frozen N0/N1 after preparation; persist votes, retry process failures.

This runner reuses materialized images and never launches generation or training.
A rejected calibration ends the run. Network/request retries stay in n1_vlm;
only an interrupted server/worker may be restarted here, at most twice.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from .common import ROOT, read, sha, write
from .n1_vlm import BASE, now, require

SESSION = "cleave-r3-vlm-longrun"


def prepare(base, source, runtime):
    base.mkdir(parents=True, exist_ok=True)
    for name, origin in (("inputs_manifest.json", source / "inputs_manifest.json"),
                         ("runtime.json", runtime)):
        target = base / name
        require(origin.is_file(), "Prepared input absent: " + str(origin))
        if target.is_file():
            require(sha(origin) == sha(target), "Prepared bytes changed; create a new run")
        else:
            shutil.copyfile(origin, target)
    write(base / "preparation.json", {"source": str(source), "utc": now(),
        "inputs_sha256": sha(base / "inputs_manifest.json"),
        "runtime_sha256": sha(base / "runtime.json"),
        "boundary": "Existing images reused; rejected older votes excluded"})


def run(base):
    base.mkdir(parents=True, exist_ok=True)
    with (base / "longrun.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {"state": "running", "pid": os.getpid(), "started_utc": now(),
                  "stages": {}, "max_worker_starts": 3}
        write(base / "followthrough_status.json", status)
        for attempt in range(1, 4):
            command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_vlm",
                "--base", str(base), "--manifest", str(base / "inputs_manifest.json"),
                "--runtime", str(base / "runtime.json"), "--wait-report"]
            with (base / "worker.log").open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                status.update(worker_pid=child.pid, worker_start=attempt, updated_utc=now())
                write(base / "followthrough_status.json", status)
                code = child.wait()
            gate = read(base / "n0_calibration.json") if (base / "n0_calibration.json").is_file() else None
            if gate and gate["status"] == "reject":
                status.update(state="failed", error="N0 rejected; no formal votes or calibration retries")
                break
            if code == 0:
                summary = read(base / "n1_summary.json")
                status.update(state=summary["status"], n1_summary_sha256=sha(base / "n1_summary.json"))
                break
            queue = read(base / "queue_status.json") if (base / "queue_status.json").is_file() else {}
            status.update(state="recovering", error=queue.get("error", "worker exited " + str(code)))
            write(base / "followthrough_status.json", status)
            if attempt < 3:
                time.sleep(30)
        else:
            status.update(state="failed")
        status.update(finished_utc=now())
        write(base / "followthrough_status.json", status)
        subprocess.run([sys.executable, "-m", "exp.paper_evidence.n1_report", "--base", str(base)],
                       cwd=ROOT, check=True)
        print("VLM_LONGRUN_FINISHED", status["state"], flush=True)


def launch(base):
    socket_dir = Path("/run") / ("weave-tmux-" + str(os.getuid()))
    socket_dir.mkdir(parents=True, exist_ok=True)
    socket = socket_dir / "r3-n1.sock"
    require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                           capture_output=True).returncode != 0, "Existing VLM longrun; do not duplicate")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_longrun", "--base", str(base)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "longrun.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", SESSION,
                    "-c", str(ROOT), shell], check=True)
    receipt = {"session": SESSION, "socket": str(socket), "command": command,
               "launched_utc": now(), "code_sha256": sha(Path(__file__))}
    write(base / "launch.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.launch:
        require(args.runtime is not None, "Explicit independently frozen runtime required")
        prepare(args.base, args.source, args.runtime)
        launch(args.base)
    else:
        run(args.base)
