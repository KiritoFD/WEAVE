"""Durable 3060 continuation: exact candidate recovery, timing, N0 then N1.

CPU F1 statistics may run while recovered candidates use the shared GPU lock.
Every stage is a separate process; failures preserve logs and prevent judging
incomplete inputs. The worker never launches another copy of the F1 queue.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .common import ROOT, read, sha, write
from .n1_inputs import BASE, F1, require

SESSION = "cleave-r3-n1-followthrough"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run(base=BASE):
    import fcntl
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    guard = (base / "followthrough.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = base / "followthrough_status.json"
    status = read(status_path) if status_path.is_file() else {"stages": {}}
    status.update(state="running", pid=os.getpid(), updated_utc=now())

    def stage(name, module, *args):
        previous = status["stages"].get(name, {})
        if previous.get("status") == "complete":
            print("REUSE", name, flush=True)
            return True
        command = [sys.executable, "-u", "-m", "exp.paper_evidence." + module, *map(str, args)]
        started = time.monotonic()
        log_path = base / "logs" / (name + ".log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status["stages"][name] = {"status": "running", "pid": child.pid,
                "command": command, "started_utc": now(), "log": str(log_path)}
            status.update(current_stage=name, updated_utc=now())
            write(status_path, status)
            code = child.wait()
        status["stages"][name].update(status="complete" if code == 0 else "failed",
            exit_code=code, elapsed_seconds=time.monotonic() - started, finished_utc=now())
        write(status_path, status)
        print("N1_FOLLOWTHROUGH", name, code, flush=True)
        return code == 0

    # Full F1 score rows now exist; input selection is output-independent.
    inputs_ok = stage("inputs", "n1_inputs", "--base", base)
    recovered = []
    if inputs_ok:
        stage("reconstruction_preflight", "n1_reconstruct", "--base", base, "--preflight")
        for arm in ("VC1", "VC4", "VI1", "VC2", "VC3"):
            recovered.append(stage("recover_" + arm, "n1_reconstruct", "--base", base, "--arm", arm))

    from .n1_vlm import wait_preparation
    require(read(F1 / "followthrough_status.json").get("state") == "complete",
            "F1 paired statistics must finish before N0 continuation")
    # N0 can overlap the final CPU report; formal judging waits for that report.
    timing = F1 / "efficiency_n1.json"
    if timing.is_file() and read(timing).get("status") == "complete":
        status["stages"]["timing"] = {"status": "complete", "reused_sha256": sha(timing)}
    else:
        stage("timing", "efficiency_n1", "--measure")

    try:
        require(inputs_ok and len(recovered) == 5 and all(recovered),
                "Candidate recovery failed; inspect individual logs")
        # Transfers finish independently. Refresh only after exact sizes exist.
        from .vlm_assets import ASSET_DIR, FILES
        while not all((ASSET_DIR / name).is_file() and
                      (ASSET_DIR / name).stat().st_size == spec["bytes"]
                      for name, spec in FILES.items()):
            status.update(state="waiting_for_judge_assets", updated_utc=now())
            write(status_path, status)
            time.sleep(30)
        require(stage("runtime", "vlm_assets", "--runtime-draft", "--runtime-output", base / "runtime.json"),
                "Runtime verification failed")
        wait_preparation(base, base / "inputs_manifest.json", base / "runtime.json")
        require(stage("N0_N1", "n1_vlm", "--base", base,
                      "--manifest", base / "inputs_manifest.json", "--runtime", base / "runtime.json", "--wait-report"),
                "N0/N1 stopped; preserve calibration/attempts and inspect logs")
        result = read(base / "n1_summary.json")
        status.update(state=result["status"], finished_utc=now(),
                      n1_summary_sha256=sha(base / "n1_summary.json"))
    except Exception as error:
        status.update(state="failed", error=str(error), finished_utc=now())
        write(status_path, status)
        raise
    write(status_path, status)
    return status


def launch(base=BASE):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    # AF_UNIX sockets belong on the WSL Linux filesystem, never DrvFS /mnt/i.
    socket_dir = Path("/run") / ("weave-tmux-" + str(os.getuid()))
    socket_dir.mkdir(parents=True, exist_ok=True)
    socket = socket_dir / "r3-n1.sock"
    require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                           capture_output=True).returncode != 0, "Existing continuation; do not duplicate")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_followthrough", "--base", str(base)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "followthrough.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", SESSION,
                    "-c", str(ROOT), shell], check=True)
    time.sleep(1)
    require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                           capture_output=True).returncode == 0,
            "tmux exited at launch; inspect continuation log before retrying")
    receipt = {"session": SESSION, "socket": str(socket), "command": command,
               "launched_utc": now(), "code_sha256": sha(Path(__file__))}
    write(base / "launch.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    import json
    print(json.dumps(launch(args.base) if args.launch else run(args.base), indent=2), flush=True)


if __name__ == "__main__":
    main()
