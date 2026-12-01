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
LLAMA_DIR = Path("/mnt/i/Latent_Style/llama-b12847/llama-b12847")
LLAMA_PREFIX = Path("/mnt/i/Latent_Style/llama-b12847")
LLAMA_CUDART = Path("/mnt/i/Latent_Style/weights/llama-b12847-cuda12.8/cudart-llama-b12847-bin-ubuntu-cuda-12.8-x64")
RUNTIME = ROOT / "runs/paper_evidence_r3/n1_3060/runtime.json"
HELP_SHA = "d56492216fc0c9d191325276436941a8e2e19345f655f37698f7b8a1c74498bf"
SERVER_SHA = "242062f13bdbf3497bd4aed66b61cdba774b677a756f13e8edc71bccca4f3dd9"
LOADER_SHA = "1d7133d7b9f94465978b2ae8d21ca3751c8dfaaecaa2d462aeaf1ec50e5c3a90"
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


def runtime_draft(*, model_dir=ASSET_DIR, output=RUNTIME):
    """Write the frozen single-slot server settings without claiming model bytes exist."""
    model_dir = Path(model_dir)
    loader = LLAMA_PREFIX / "noble-libs/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    library_dirs = (LLAMA_PREFIX / "noble-libs/usr/lib/x86_64-linux-gnu",
                    LLAMA_DIR, LLAMA_CUDART, Path("/usr/lib/wsl/lib"))
    library_path = ":".join(str(path) for path in library_dirs)
    binary = LLAMA_DIR / "llama-server"
    image_model = model_dir / "Qwen3VL-8B-Instruct-Q4_K_M.gguf"
    mmproj = model_dir / "mmproj-Qwen3VL-8B-Instruct-F16.gguf"
    prefix_receipt = LLAMA_PREFIX / "n1_preflight_receipt.json"
    preflight = read(prefix_receipt) if prefix_receipt.is_file() else {}
    preflight_hashes = preflight.get("runtime", {})
    help_hashes = preflight.get("help", {})
    payload = {
        "schema": "n1_vlm_runtime_v1", "model_id": REPO_ID,
        "model_revision": REVISION, "model_ready": False,
        "files": [
            {"role": "language_model_q4_k_m", "path": str(image_model),
             "sha256": FILES[image_model.name]["sha256"],
             "expected_sha256": FILES[image_model.name]["sha256"],
             "actual_sha256": sha(image_model) if image_model.is_file() else None,
             "verified": bool(image_model.is_file() and _verified(image_model, FILES[image_model.name]).get("verified"))},
            {"role": "vision_projector_fp16", "path": str(mmproj),
             "sha256": FILES[mmproj.name]["sha256"],
             "expected_sha256": FILES[mmproj.name]["sha256"],
             "actual_sha256": sha(mmproj) if mmproj.is_file() else None,
             "verified": bool(mmproj.is_file() and _verified(mmproj, FILES[mmproj.name]).get("verified"))},
        ],
        "server": {
            "cwd": str(LLAMA_DIR),
            "command": [str(loader), "--library-path", library_path, str(binary),
                        "-m", str(image_model), "--mmproj", str(mmproj),
                        "--host", "127.0.0.1", "--port", "8091", "--ctx-size", "8192",
                        "--parallel", "1", "--gpu-layers", "auto", "--flash-attn", "on",
                        "--batch-size", "1024", "--ubatch-size", "256",
                        "--image-min-tokens", "1024"],
            "binary_path": str(binary),
            "env": {"LD_LIBRARY_PATH": library_path},
            "url": "http://127.0.0.1:8091", "binary_sha256": SERVER_SHA,
            "binary_sha256_verified": preflight_hashes.get("binary_sha256") == SERVER_SHA,
            "help_sha256": HELP_SHA, "help_sha256_verified": help_hashes.get("sha256") == HELP_SHA,
            "llama_revision": LLAMA_REVISION, "release": LLAMA_RELEASE,
            "loader_path": str(loader), "loader_sha256": LOADER_SHA,
            "isolated_runtime": "Ubuntu Noble libc/libstdc++ extracted under I-drive prefix; system libraries unchanged",
            "launch_policy": "N0/N1 serial runner only; not launched during asset preparation",
        },
        "generation": {"temperature": 0, "seed": 20261130, "max_tokens": 384,
                       "ctx_size": 8192, "image_side": 512, "timeout_seconds": 180,
                       "parallel_requests": 1, "image_labels": True, "cache_prompt": False,
                       "image_min_tokens": 1024,
                       "request_schema": "OpenAI chat.completions with labelled image_url data URI",
                       "transport_revision": "Explicit image role labels; no cross-request prompt cache; llama Qwen-VL grounding minimum"},
        "precision": "Q4_K_M language weights + FP16 vision projector",
        "calibration": {"status": "pending N0", "formal_results_must_not_start_until_pass": True},
        "drafted_utc": _utc(),
    }
    payload["all_assets_ready"] = all(item["verified"] for item in payload["files"])
    payload["model_ready"] = payload["all_assets_ready"]
    payload["cuda_libraries_present"] = all((LLAMA_CUDART / name).is_file()
        for name in ("libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"))
    payload["server_ready"] = (payload["server"]["binary_sha256_verified"]
                                and payload["server"]["help_sha256_verified"]
                                and payload["cuda_libraries_present"]
                                and sha(loader) == LOADER_SHA if loader.is_file() else False)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write(output, payload)
    return payload


def server_preflight(output=None):
    """CPU-only preflight: verify pinned ELF hashes, isolated loader, version and flags."""
    loader = LLAMA_PREFIX / "noble-libs/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    binary = LLAMA_DIR / "llama-server"
    libraries = (LLAMA_PREFIX / "noble-libs/usr/lib/x86_64-linux-gnu", LLAMA_DIR, LLAMA_CUDART)
    library_path = ":".join(map(str, libraries))
    report = {"schema": "n1_llama_cpu_preflight_v1", "utc": _utc(), "gpu_used": False,
              "runtime": {"loader": str(loader), "loader_sha256": sha(loader) if loader.is_file() else None,
                          "library_path": library_path, "binary": str(binary),
                          "binary_sha256": sha(binary) if binary.is_file() else None},
              "status": "failed"}
    if not loader.is_file() or not binary.is_file():
        report["error"] = "Isolated loader or pinned server binary is missing"
    else:
        def invoke(*args):
            return subprocess.run([str(loader), "--library-path", library_path, str(binary), *args],
                                  capture_output=True, text=True, timeout=60)
        version = invoke("--version")
        help_result = invoke("--help")
        help_text = help_result.stdout + help_result.stderr
        required = ("--ctx-size", "--flash-attn", "--gpu-layers", "--parallel",
                    "--batch-size", "--ubatch-size", "--mmproj", "--mmproj-offload",
                    "--image-max-tokens", "--jinja", "--temp", "--seed")
        report["version"] = {"exit_code": version.returncode,
                             "text": (version.stdout + version.stderr).strip()}
        report["help"] = {"exit_code": help_result.returncode,
                          "sha256": hashlib.sha256(help_text.encode()).hexdigest(),
                          "required_flags": {flag: flag in help_text for flag in required}}
        report["status"] = "complete" if version.returncode == 0 and help_result.returncode == 0 \
            and all(report["help"]["required_flags"].values()) else "failed"
        if output is not None:
            Path(output).write_text(help_text, encoding="utf-8")
    receipt_path = LLAMA_PREFIX / "n1_preflight_receipt.json"
    write(receipt_path, report)
    if report["status"] == "failed":
        report["receipt_path"] = str(receipt_path)
        return report
    runtime_draft(output=RUNTIME)
    report["receipt_path"] = str(receipt_path)
    return report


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
    parser.add_argument("--runtime-draft", action="store_true",
                        help="Write frozen N1 server/request settings; asset files may still be pending")
    parser.add_argument("--runtime-output", type=Path, default=RUNTIME)
    parser.add_argument("--server-preflight", action="store_true",
                        help="Run pinned llama-server --version/--help through the isolated loader; no server/model")
    parser.add_argument("--help-output", type=Path,
                        default=ROOT / "runs/paper_evidence_r3/n1_3060/llama_server_help.txt")
    args = parser.parse_args()
    if args.range_download:
        print(json.dumps(download_bundle(args.asset_dir, kind=args.range_download), indent=2), flush=True)
        return
    if args.runtime_draft:
        print(json.dumps(runtime_draft(model_dir=args.asset_dir, output=args.runtime_output), indent=2), flush=True)
        return
    if args.server_preflight:
        print(json.dumps(server_preflight(args.help_output), indent=2), flush=True)
        return
    result = audit(args.asset_dir, prepare=args.prepare)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write(args.receipt, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if args.prepare and not result["all_assets_verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
