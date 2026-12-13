"""Pinned, predeclared Qwen2.5-VL-7B fallback assets; never mix judge votes."""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from .common import ROOT, read, sha, write
from .vlm_assets import _range_download
import paths

REPO_ID = "lmstudio-community/Qwen2.5-VL-7B-Instruct-GGUF"
REVISION = "2d350a1a14df15a8df7c51f96fb680e566399488"
DOWNLOAD_ENDPOINT = "https://hf-mirror.com"
ASSET_DIR = paths.asset_root() / "weights" / "qwen2.5-vl-7b-instruct-gguf"
FILES = {
    "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf": {
        "bytes": 4_683_072_032,
        "sha256": "08b4e59684acb6262e3b127dbaee3bf0d6d29b0f364ac346a18467e9354f9972",
        "role": "language_model_q4_k_m"},
    "mmproj-model-f16.gguf": {
        "bytes": 1_354_162_912,
        "sha256": "c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde",
        "role": "vision_projector_fp16"},
}


def prepare(template, output):
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for name, spec in FILES.items():
        # This public mirror resolves the same pinned revision; file SHA is authoritative.
        # Direct huggingface.co is unreachable from the 3060 network.
        url = f"{DOWNLOAD_ENDPOINT}/{REPO_ID}/resolve/{REVISION}/{name}"
        _range_download(name, spec, ASSET_DIR, url)
    runtime = copy.deepcopy(read(template))
    runtime.update(model_id=REPO_ID, model_revision=REVISION,
                   precision="Community Q4_K_M language quantization + FP16 vision projector")
    runtime["files"] = []
    command = runtime["server"]["command"]
    for name, spec in FILES.items():
        path = ASSET_DIR / name
        actual = sha(path)
        if actual != spec["sha256"]:
            raise ValueError("Fallback asset hash differs: " + name)
        runtime["files"].append({**spec, "path": str(path), "verified": True,
                                 "actual_sha256": actual})
        flag = "-m" if spec["role"] == "language_model_q4_k_m" else "--mmproj"
        command[command.index(flag) + 1] = str(path)
    runtime["fallback_boundary"] = "User-planned 7B fallback; independently calibrate unchanged gate and rubric; preserve all 8B rejections"
    write(output, runtime)
    print("FALLBACK_READY", str(output), flush=True)


def follow(prior, base):
    """Run only the user-planned fallback after the primary attempt has ended."""
    from .n1_longrun import prepare as prepare_run, run
    from .n1_vlm import now
    base.mkdir(parents=True, exist_ok=True)
    state_path = base / "preparation_status.json"
    while True:
        path = prior / "followthrough_status.json"
        state = read(path) if path.is_file() else {}
        if state.get("state") in ("complete", "partial", "failed"):
            break
        write(state_path, {"state": "waiting_for_primary", "prior": str(prior), "utc": now()})
        time.sleep(30)
    gate = read(prior / "n0_calibration.json")
    if gate["status"] == "pass":
        write(state_path, {"state": "not_needed_primary_passed", "utc": now()})
        return
    write(state_path, {"state": "downloading_pinned_fallback", "prior_protocol_hash": gate["protocol_hash"], "utc": now()})
    output = base / "fallback_runtime.json"
    try:
        prepare(prior / "runtime.json", output)
        prepare_run(base, prior, output)
        write(state_path, {"state": "ready_for_independent_calibration", "utc": now()})
        run(base)
    except Exception as error:
        write(state_path, {"state": "failed", "error": str(error), "utc": now()})
        raise


def launch(prior, base):
    from .n1_vlm import require, now
    base.mkdir(parents=True, exist_ok=True)
    socket = Path("/run") / ("weave-tmux-" + str(os.getuid())) / "r3-n1.sock"
    socket.parent.mkdir(parents=True, exist_ok=True)
    session = "cleave-r3-vlm-fallback"
    require(subprocess.run(["tmux", "-S", str(socket), "has-session", "-t", session],
                           capture_output=True).returncode != 0, "Existing fallback; do not duplicate")
    command = [sys.executable, "-u", "-m", "exp.paper_evidence.vlm_fallback",
               "--prior", str(prior), "--base", str(base)]
    shell = shlex.join(command) + " > " + shlex.quote(str(base / "fallback.log")) + " 2>&1"
    subprocess.run(["tmux", "-S", str(socket), "new-session", "-d", "-s", session,
                    "-c", str(ROOT), shell], check=True)
    write(base / "launch.json", {"session": session, "socket": str(socket), "utc": now(), "command": command})
    print("FALLBACK_QUEUED", session, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.prior:
        if args.base is None:
            parser.error("--prior requires --base")
        (launch if args.launch else follow)(args.prior, args.base)
    else:
        if args.template is None or args.output is None:
            parser.error("asset preparation requires --template and --output")
        prepare(args.template, args.output)
