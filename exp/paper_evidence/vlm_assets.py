"""Pinned, CPU-only preparation and verification for the 3060 Qwen3-VL judge.

This command downloads only the two reviewed official GGUF files. It does not
install Python packages, build llama.cpp, allocate CUDA, or launch a server.
The caller must explicitly request ``--prepare``; default is read-only audit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

from .common import ROOT, read, sha, write

REPO_ID = "Qwen/Qwen3-VL-8B-Instruct-GGUF"
REVISION = "f982a07559d4a2f6c8744d840bf6fccab30eea96"
ASSET_DIR = Path("/mnt/i/Latent_Style/weights/qwen3-vl-8b-instruct-gguf")
LLAMA_DIR = Path("/mnt/i/Latent_Style/llama.cpp")
LLAMA_RELEASE = "b12847"
LLAMA_REVISION = "e18d1b21505423004e48b85403e3c699407e97c1"
FILES = {
    "Qwen3VL-8B-Instruct-Q4_K_M.gguf": {
        "bytes": 5_027_784_800,
        "sha256": "67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2",
        "role": "language_model_q4_k_m",
    },
    "mmproj-Qwen3VL-8B-Instruct-F16.gguf": {
        "bytes": 1_159_029_824,
        "sha256": "ca524100ebf825c9a870db1c580d03879e0da0ab2541697e2458e64891cf9d38",
        "role": "vision_projector_fp16",
    },
}
ASSET_BYTES = sum(row["bytes"] for row in FILES.values())
BUFFER_BYTES = 1_000_000_000
RECEIPT = ROOT / "runs/paper_evidence_r3/vlm_asset_receipt.json"
BINARY_FILES = {
    "llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz": {
        "bytes": 227_462_811,
        "sha256": "c6c776bc19f6e1e4d1265837e12d47e4392bcf7e8f5b2d764fe6b2285677e90d",
    },
    "cudart-llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz": {
        "bytes": 594_379_368,
        "sha256": "faf5e3738c681e401d7cdf801bd1711e4127d1f05508a2f1d883ce135063d50c",
    },
}


def _url(name: str) -> str:
    return f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{name}"


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _toolchain_probe() -> dict:
    """Probe only fixed expected paths; do not scan drives or launch CUDA work."""
    candidates = {
        "llama_server": LLAMA_DIR / "build/bin/llama-server",
        "nvcc_path": Path("/usr/local/cuda/bin/nvcc"),
        "cmake_path": Path("/usr/bin/cmake"),
        "cmake_local": Path("/usr/local/bin/cmake"),
    }
    result = {name: {"path": str(path), "present": path.is_file()}
              for name, path in candidates.items()}
    for name, path in candidates.items():
        if name in ("llama_server", "nvcc_path") and path.is_file():
            proc = subprocess.run([str(path), "--version"], text=True, capture_output=True, timeout=10)
            result[name]["version_exit_code"] = proc.returncode
            result[name]["version"] = (proc.stdout or proc.stderr).splitlines()[:2]
    result["cuda_runtime"] = shutil.which("nvidia-smi") is not None
    result["python"] = sys.executable
    return result


def _verified(path: Path, contract: dict) -> dict:
    if not path.is_file():
        return {"present": False, "path": str(path)}
    size = path.stat().st_size
    digest = _hash_file(path)
    return {"present": True, "path": str(path), "bytes": size, "sha256": digest,
            "verified": size == contract["bytes"] and digest == contract["sha256"]}


def _download(name: str, contract: dict, directory: Path, timeout: int = 180) -> dict:
    destination = directory / name
    current = _verified(destination, contract)
    if current.get("verified"):
        return current
    part = destination.with_name(destination.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset > contract["bytes"]:
        part.unlink()
        offset = 0
    request = urllib.request.Request(_url(name), headers={"User-Agent": "WEAVE-R3-pinned-asset-preparer/1"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"HF download failed for {name}; partial file is preserved: {exc}") from exc
    status = getattr(response, "status", response.getcode())
    if offset and status != 206:
        response.close()
        part.unlink(missing_ok=True)
        offset = 0
        response = urllib.request.urlopen(
            urllib.request.Request(_url(name), headers={"User-Agent": "WEAVE-R3-pinned-asset-preparer/1"}),
            timeout=timeout)
        status = getattr(response, "status", response.getcode())
    content_range = response.headers.get("Content-Range", "")
    if offset and not content_range.startswith(f"bytes {offset}-"):
        response.close()
        raise RuntimeError(f"Unexpected Content-Range for {name}: {content_range!r}; preserved partial file")
    mode = "ab" if offset else "wb"
    received = offset
    last_report = received
    last_report_time = __import__("time").monotonic()
    started = last_report_time
    try:
        with response, part.open(mode) as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                received += len(block)
                now = __import__("time").monotonic()
                if received - last_report >= 32 * 1024 * 1024 or now - last_report_time >= 15:
                    output.flush()
                    print(json.dumps({"download": name, "bytes": received,
                                      "total": contract["bytes"],
                                      "avg_mib_s": round((received-offset)/max(now-started, 1), 3),
                                      "eta_seconds": round((contract["bytes"]-received)/max((received-offset)/max(now-started, 1), .001)),
                                      "utc": _utc()}), flush=True)
                    last_report = received
                    last_report_time = now
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError(f"Download interrupted for {name}; resumable partial is preserved: {exc}") from exc
    if received != contract["bytes"]:
        raise RuntimeError(f"Wrong downloaded byte count for {name}: {received} != {contract['bytes']}")
    digest = _hash_file(part)
    if digest != contract["sha256"]:
        raise RuntimeError(f"SHA256 mismatch for {name}: {digest}")
    os.replace(part, destination)
    return _verified(destination, contract)


def _range_download(name, contract, directory, url):
    """Bounded HTTP ranges avoid a stalled Xet full-file session on Windows."""
    import requests
    destination = directory / name
    current = _verified(destination, contract)
    if current.get("verified"):
        return current
    partial = destination.with_name(name + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset > contract["bytes"]:
        raise ValueError("Partial file exceeds pinned byte count: " + str(partial))
    initial, started, failures = offset, time.monotonic(), 0
    session = requests.Session()
    session.headers.update({"User-Agent": "WEAVE-R3-pinned-assets/1"})
    with partial.open("ab" if offset else "wb") as output:
        while offset < contract["bytes"]:
            end = min(offset + 32 * 1024 * 1024 - 1, contract["bytes"] - 1)
            beginning = offset
            try:
                with session.get(url, headers={"Range": f"bytes={offset}-{end}"},
                                 stream=True, timeout=(30, 180)) as response:
                    expected = f"bytes {offset}-{end}/{contract['bytes']}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise RuntimeError(f"Unexpected range response {response.status_code}: "
                                           f"{response.headers.get('Content-Range')}")
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            output.write(block)
                            offset += len(block)
                if offset != end + 1:
                    raise RuntimeError(f"Incomplete range: {beginning}-{end}, received through {offset}")
                failures = 0
            except (requests.RequestException, OSError, RuntimeError) as error:
                output.flush()
                failures += 1
                print(json.dumps({"event": "retry", "file": name, "bytes": offset,
                                  "attempt": failures, "error": str(error)[:200]}), flush=True)
                if failures >= 5:
                    raise RuntimeError("Five consecutive download failures; partial preserved") from error
                time.sleep(min(30, failures * 5))
                continue
            output.flush()
            elapsed = max(time.monotonic() - started, .01)
            speed = (offset - initial) / elapsed
            print(json.dumps({"file": name, "bytes": offset, "total": contract["bytes"],
                              "mib_s": round(speed / 1024**2, 3),
                              "eta_seconds": round((contract["bytes"] - offset) / max(speed, .01)),
                              "utc": _utc()}), flush=True)
    digest = _hash_file(partial)
    if digest != contract["sha256"]:
        raise RuntimeError(f"Final SHA mismatch for {name}: {digest}")
    os.replace(partial, destination)
    print("VERIFIED", name, contract["bytes"], digest, flush=True)
    return _verified(destination, contract)


def download_bundle(directory, *, kind="model"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    contracts = FILES if kind == "model" else BINARY_FILES
    records = {}
    for name, contract in contracts.items():
        url = _url(name) if kind == "model" else (
            f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{name}")
        records[name] = _range_download(name, contract, directory, url)
    result = {"kind": kind, "files": records, "complete": True, "utc": _utc()}
    write(directory / "download_verified.json", result)
    return result


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _usage_path(directory: Path) -> Path:
    """Map the fixed WSL I-drive destination to a local I: volume for audit."""
    if directory.exists():
        return directory
    text = str(directory).replace("\\", "/")
    marker = "/mnt/i/"
    if text.lower().startswith(marker):
        mount = Path("/mnt/i")
        if mount.exists():
            return mount
        tail = text[len(marker):].replace("/", "\\")
        candidate = Path("I:/") / tail
        if candidate.exists():
            return candidate
        return Path("I:/")
    return directory.parent if directory.parent.exists() else Path.cwd()


def audit(directory: Path = ASSET_DIR, *, prepare: bool = False) -> dict:
    directory = Path(directory)
    usage = shutil.disk_usage(_usage_path(directory))
    files = {name: _verified(directory / name, contract) for name, contract in FILES.items()}
    receipt = {
        "schema": "r3_qwen3_vl_8b_gguf_assets_v1", "recorded_utc": _utc(),
        "model_repo": REPO_ID, "model_revision": REVISION,
        "llama_cpp_release": LLAMA_RELEASE, "llama_cpp_revision": LLAMA_REVISION,
        "asset_dir": str(directory), "expected_bytes": ASSET_BYTES,
        "free_bytes_before": usage.free, "toolchain": _toolchain_probe(),
        "files": {name: {**FILES[name], **files[name]} for name in FILES},
        "download_requested": prepare,
    }
    if prepare:
        if usage.free < ASSET_BYTES + BUFFER_BYTES:
            raise RuntimeError(f"Insufficient free space on I drive: {usage.free} bytes; "
                               f"need at least {ASSET_BYTES + BUFFER_BYTES}")
        directory.mkdir(parents=True, exist_ok=True)
        receipt["files"] = {name: {**FILES[name], **_download(name, FILES[name], directory)}
                            for name in FILES}
    receipt["all_assets_verified"] = all(v.get("verified") for v in receipt["files"].values())
    receipt["free_bytes_after"] = shutil.disk_usage(_usage_path(directory)).free
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Download exactly the two pinned files")
    parser.add_argument("--asset-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--receipt", type=Path, default=RECEIPT)
    parser.add_argument("--range-download", choices=("model", "binary"),
                        help="Download only the pinned bundle, without any server or CUDA operation")
    args = parser.parse_args()
    if args.range_download:
        print(json.dumps(download_bundle(args.asset_dir, kind=args.range_download), indent=2), flush=True)
        return
    result = audit(args.asset_dir, prepare=args.prepare)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write(args.receipt, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if args.prepare and not result["all_assets_verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
