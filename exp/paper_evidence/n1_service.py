"""Persistent single-GPU VLM service, independent of evaluation acceptance."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request

from .common import ROOT, read, sha, write
from .n1_vlm import F1, api_request, append, image_uri, now, require, validate_runtime

SESSION = "cleave-r3-vlm-service"


def healthy(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url + "/health", timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


def diagnose(runtime, manifest, base):
    pairs = read(manifest)["calibrations"]
    pair = next(item for item in pairs if item["calibration_kind"] == "structure")
    for role in ("source", "candidate_a", "candidate_b"):
        uri, identity = image_uri(pair["images"][role])
        prompt = ("Describe only this image: its objects, their positions, and whether the "
                  "image has visible rectangular tile boundaries or a scrambled layout. "
                  "Do not infer any desired art movement. Use fewer than 100 words.")
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": uri}}]}],
            "temperature": 0, "max_tokens": 220, "cache_prompt": False}
        response, text = api_request(runtime["server"]["url"], body, 180)
        append(base / "visual_diagnostics.jsonl", {"role": role, "identity": identity,
            "prompt": prompt, "response": response, "text": text, "utc": now(),
            "evidence_role": "Single-image software diagnosis only; not N0 or formal votes"})


def run(base, runtime_path, manifest=None):
    base.mkdir(parents=True, exist_ok=True)
    runtime = validate_runtime(runtime_path)
    server = runtime["server"]
    env = os.environ.copy()
    env.update(server.get("env", {}))
    env["CUDA_VISIBLE_DEVICES"] = "0"
    with (base / "service.lock").open("a") as service_lock, (F1 / "queue.lock").open("a") as gpu_lock:
        fcntl.flock(service_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                        "--format=csv,noheader"], text=True).strip()
        require(not busy, "GPU already occupied: " + busy)
        status = {"state": "starting", "supervisor_pid": os.getpid(),
                  "runtime_sha256": sha(runtime_path), "model_id": runtime["model_id"],
                  "url": server["url"], "started_utc": now(),
                  "evaluation_status": "N0 rejected; service availability is not judge acceptance"}
        write(base / "status.json", status)
        for attempt in range(1, 4):
            with (base / "server.log").open("a") as log:
                process = subprocess.Popen(server["command"], cwd=server.get("cwd", ROOT),
                    env=env, stdout=log, stderr=subprocess.STDOUT)
                status.update(state="starting", server_pid=process.pid, server_start=attempt,
                              updated_utc=now())
                write(base / "status.json", status)
                try:
                    deadline = time.monotonic() + 600
                    while process.poll() is None and time.monotonic() < deadline:
                        if healthy(server["url"]):
                            break
                        time.sleep(5)
                    require(process.poll() is None and healthy(server["url"]),
                            "VLM startup failed; inspect server.log")
                    status.update(state="ready", ready_utc=now(), updated_utc=now())
                    write(base / "status.json", status)
                    if manifest and not (base / "visual_diagnostics.jsonl").is_file():
                        try:
                            diagnose(runtime, manifest, base)
                        except Exception as error:
                            status["diagnostic_error"] = str(error)
                    failures = 0
                    while process.poll() is None:
                        failures = 0 if healthy(server["url"]) else failures + 1
                        require(failures < 3, "Three consecutive health checks failed")
                        status.update(state="ready", updated_utc=now())
                        write(base / "status.json", status)
                        time.sleep(30)
                    raise RuntimeError("VLM exited with code " + str(process.returncode))
                except Exception as error:
                    status.update(state="recovering" if attempt < 3 else "failed",
                                  error=str(error), updated_utc=now())
                    write(base / "status.json", status)
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            if attempt < 3:
                time.sleep(30)


def launch(base, runtime, manifest):
    base.mkdir(parents=True, exist_ok=True)
    socket = Path("/run") / ("weave-tmux-" + str(os.getuid())) / "r3-n1.sock"
    socket.parent.mkdir(parents=True, exist_ok=True)
    require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", SESSION],
                           capture_output=True).returncode != 0, "VLM service already running")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.n1_service",
               "--base", str(base), "--runtime", str(runtime)]
    if manifest:
        command += ["--manifest", str(manifest)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "service.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", SESSION,
                    "-c", str(ROOT), shell], check=True)
    receipt = {"session": SESSION, "socket": str(socket), "command": command,
               "launched_utc": now(), "code_sha256": sha(Path(__file__))}
    write(base / "launch.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    (launch if args.launch else run)(args.base, args.runtime, args.manifest)
