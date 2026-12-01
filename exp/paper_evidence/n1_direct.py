"""User-authorized full blind judging through the persistent VLM service."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .common import ROOT, read, sha, write
from . import n1_vlm as judge

SESSION = "cleave-r3-vlm-blind"
MODE = "user_authorized_full_blind_without_calibration_gate"


def prepare(base, source):
    base.mkdir(parents=True, exist_ok=True)
    for name in ("inputs_manifest.json", "runtime.json", "n0_calibration.json"):
        origin, destination = source / name, base / name
        judge.require(origin.is_file(), "Missing prepared file: " + str(origin))
        if destination.exists():
            judge.require(sha(origin) == sha(destination), "Prepared file changed: " + name)
        else:
            shutil.copyfile(origin, destination)


def run(base):
    with (base / "direct.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {"state": "running", "mode": MODE, "started_utc": judge.now()}
        write(base / "followthrough_status.json", status)
        try:
            manifest = base / "inputs_manifest.json"
            runtime_path = base / "runtime.json"
            data, missing = judge.validate_manifest(manifest, strict=True, allow_expected_missing=True)
            runtime = judge.validate_runtime(runtime_path)
            protocol = {"schema": "n1_vlm_protocol_v1", "mode": MODE,
                "authorization": "User explicitly requested full blind judging regardless of N0 on 2026-11-30",
                "manifest_sha256": sha(manifest), "runtime_sha256": sha(runtime_path),
                "runtime": runtime, "prompt": judge.PROMPT, "axes": list(judge.AXES),
                "seed": judge.SEED, "preprocess": judge.PREPROCESS,
                "formal_calls": 840, "calibration_receipt_sha256": sha(base / "n0_calibration.json"),
                "calibration_status": "reject; retained for disclosure, does not block this authorized run",
                "max_attempts_per_call": 3, "source_bootstrap_draws": 4000,
                "code_sha256": sha(Path(judge.__file__)), "runner_sha256": sha(Path(__file__)),
                "missing_input_policy": "Four frozen missing Seedream pairs remain in planned denominator; no replacements"}
            protocol["protocol_hash"] = judge.digest(protocol)
            path = base / "protocol.json"
            if path.exists():
                judge.require(read(path) == protocol, "Protocol changed; preserve existing votes")
            else:
                write(path, protocol)
            opener = judge.urllib.request.build_opener(judge.urllib.request.ProxyHandler({}))
            with opener.open(runtime["server"]["url"] + "/health", timeout=10) as response:
                judge.require(response.status == 200, "Persistent VLM service not healthy")
            rows = judge.run_pairs(base, data["pairs"], runtime, protocol, "formal")
            missing_pairs = {judge.pair_identity(pair) for pair in data["pairs"]
                if any(not image.get("resolved") for image in pair["images"].values())}
            result = judge.summarize(data["pairs"], rows, missing_pairs)
            result.update(protocol_hash=protocol["protocol_hash"], completed_utc=judge.now(),
                mode=MODE, calibration_accepted=False,
                judge_boundary="User-authorized full blind run; N0 rejection disclosed; not calibration-validated evidence")
            write(base / "n1_summary.json", result)
            status.update(state=result["status"], finished_utc=judge.now())
            write(base / "followthrough_status.json", status)
            from .n1_report import render
            render(base)
        except Exception as error:
            status.update(state="failed", error=str(error), finished_utc=judge.now())
            write(base / "followthrough_status.json", status)
            raise


def launch(base, source):
    prepare(base, source)
    socket = Path("/run/weave-tmux-0/r3-n1.sock")
    judge.require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                                 capture_output=True).returncode != 0, "Blind worker already running")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_direct", "--base", str(base)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "worker.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", SESSION,
                    "-c", str(ROOT), shell], check=True)
    receipt = {"session": SESSION, "socket": str(socket), "command": command,
               "launched_utc": judge.now(), "mode": MODE}
    write(base / "launch.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=judge.BASE / "judge_qwen25")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.launch:
        launch(args.base, args.source)
    else:
        run(args.base)
