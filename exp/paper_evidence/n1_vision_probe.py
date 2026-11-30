"""Small transport diagnostics, separate from calibration and formal votes."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from .common import ROOT, read, write
from .n1_vlm import F1, api_request, append, now, require, validate_runtime


def run(runtime_path, base):
    import fcntl
    from PIL import Image
    runtime = validate_runtime(runtime_path)
    base.mkdir(parents=True, exist_ok=True)
    with (F1 / "queue.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        env = os.environ.copy()
        env.update(runtime["server"].get("env", {}))
        with (base / "server.log").open("a") as log:
            server = subprocess.Popen(runtime["server"]["command"],
                cwd=runtime["server"].get("cwd", ROOT), env=env,
                stdout=log, stderr=subprocess.STDOUT)
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                for _ in range(120):
                    require(server.poll() is None, "Probe server exited")
                    try:
                        with opener.open(runtime["server"]["url"] + "/health", timeout=3):
                            break
                    except OSError:
                        time.sleep(5)
                else:
                    raise RuntimeError("Probe health timeout")
                images = []
                for color in ("red", "blue"):
                    out = io.BytesIO()
                    Image.new("RGB", (512, 512), color).save(out, format="PNG")
                    images.append({"type": "image_url", "image_url": {"url":
                        "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()}})
                for name, content in (
                    ("red", [images[0], {"type": "text", "text": "What color fills this image? Answer with one color word."}]),
                    ("blue", [images[1], {"type": "text", "text": "What color fills this image? Answer with one color word."}]),
                    ("ordered", [{"type": "text", "text": "Image 1:"}, images[0],
                        {"type": "text", "text": "Image 2:"}, images[1],
                        {"type": "text", "text": "Name the fill color of each image in order. Return JSON with keys image1 and image2."}]),
                    ("reversed", [{"type": "text", "text": "Image 1:"}, images[1],
                        {"type": "text", "text": "Image 2:"}, images[0],
                        {"type": "text", "text": "Name the fill color of each image in order. Return JSON with keys image1 and image2."}]),
                ):
                    body = {"messages": [{"role": "user", "content": content}],
                        "temperature": 0, "max_tokens": 64, "cache_prompt": False}
                    response, text = api_request(runtime["server"]["url"], body, 180)
                    append(base / "responses.jsonl", {"name": name, "text": text,
                        "response": response, "utc": now(), "evidence_role": "transport diagnostic only"})
                    print(name, text, flush=True)
                write(base / "status.json", {"status": "complete", "runtime": str(runtime_path), "utc": now()})
            finally:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    run(args.runtime, args.base)
