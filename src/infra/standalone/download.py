"""Download pinned public HELIOS runtime or full referee model assets."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

TORCH_WEIGHTS = {
    "convnext_tiny-983f1562.pth": ("https://download.pytorch.org/models/convnext_tiny-983f1562.pth", 114_419_221,
                                  "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"),
    "vgg16-397923af.pth": ("https://download.pytorch.org/models/vgg16-397923af.pth", 553_433_881,
                           "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"),
}
HF_MODELS = {
    "CSD": ("tomg-group-umd/CSD-ViT-L", "5bc26a6fb0487f3f00a2a7313135103a005b1b67", "hf"),
    "DINOv2": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056", "hf/hub"),
    "CLIP": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "hf/hub"),
}
HF_FILES = {
    "CSD": ["pytorch_model.bin"],
    "DINOv2": ["config.json", "preprocessor_config.json", "model.safetensors"],
    "CLIP": ["config.json", "preprocessor_config.json", "pytorch_model.bin", "merges.txt",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"],
}
HF_SHA256 = {
    "CSD": {"pytorch_model.bin": "40e92fad63a361b8136100cd234c42d401ef9b34ff1748234318929ebcc7e7a1"},
    "DINOv2": {
        "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
        "preprocessor_config.json": "14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
        "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
    },
    "CLIP": {
        "config.json": "b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
        "preprocessor_config.json": "910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
        "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
        "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
        "special_tokens_map.json": "f8c0d6c39aee3f8431078ef6646567b0aba7f2246e9c54b8b99d55c22b707cbf",
        "tokenizer.json": "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
        "tokenizer_config.json": "34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
        "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    },
}
CLIP_SOURCE = "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
LPIPS_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path, expected_bytes: int, expected_sha256: str) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == expected_bytes and sha256_file(destination) == expected_sha256:
        return {"path": destination.as_posix(), "bytes": expected_bytes, "sha256": expected_sha256}
    if destination.exists():
        destination.unlink()
    temporary = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    chunk_bytes = 16 * 1024 * 1024
    try:
        with temporary.open("wb") as output:
            start = 0
            while start < expected_bytes:
                end = min(expected_bytes, start + chunk_bytes) - 1
                request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                expected_chunk = end - start + 1
                expected_range = f"bytes {start}-{end}/{expected_bytes}"
                received = 0
                attempt = 0
                while received == 0:
                    attempt += 1
                    try:
                        with urllib.request.urlopen(request, timeout=120) as response:
                            if (response.status != 206 or response.headers.get("Content-Range") != expected_range
                                    or int(response.headers.get("Content-Length", "-1")) != expected_chunk):
                                raise ValueError(f"unexpected ranged response for {url}: {dict(response.headers)}")
                            while received < expected_chunk:
                                block = response.read(min(1024 * 1024, expected_chunk - received))
                                if not block:
                                    break
                                output.write(block)
                                digest.update(block)
                                received += len(block)
                    except (http.client.HTTPException, OSError, TimeoutError, urllib.error.URLError):
                        if attempt >= 5:
                            raise
                    if attempt >= 5 and received == 0:
                        raise EOFError(f"no bytes received for {url} range {expected_range}")
                start += received
        if temporary.stat().st_size != expected_bytes or digest.hexdigest() != expected_sha256:
            raise ValueError(f"pinned weight size/SHA-256 mismatch: {url}")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {"path": destination.as_posix(), "bytes": expected_bytes, "sha256": expected_sha256}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path("external_assets/eval_cache"))
    parser.add_argument("--profile", choices=("runtime", "full-evaluation"), default="runtime")
    args = parser.parse_args()
    cache = args.cache_root.resolve()
    assets = {name: fetch(url, cache / "torch/hub/checkpoints" / name, size, digest)
              for name, (url, size, digest) in TORCH_WEIGHTS.items()}
    if args.profile == "full-evaluation":
        subprocess.run([sys.executable, "-m", "pip", "install", "lpips==0.1.4", CLIP_SOURCE], check=True)
        import lpips
        lpips_weights = Path(lpips.__file__).resolve().parent / "weights/v0.1/alex.pth"
        if sha256_file(lpips_weights) != LPIPS_SHA256:
            raise ValueError(f"pinned LPIPS Alex weight SHA-256 mismatch: {lpips_weights}")
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub==1.26.1"], check=True)
            from huggingface_hub import snapshot_download
        for name, (repo, revision, parent) in HF_MODELS.items():
            local = cache / parent / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
            snapshot_download(repo_id=repo, revision=revision, local_dir=local,
                              allow_patterns=HF_FILES[name])
            present = {path.relative_to(local).as_posix() for path in local.rglob("*") if path.is_file()}
            missing = set(HF_FILES[name]) - present
            if missing:
                raise FileNotFoundError(f"pinned {name} snapshot lacks {sorted(missing)}")
            for rel, expected_sha256 in HF_SHA256[name].items():
                if sha256_file(local / rel) != expected_sha256:
                    raise ValueError(f"pinned {name} file SHA-256 mismatch: {rel}")
            assets[name] = {"repo": repo, "revision": revision,
                            "files": [{"path": (Path(parent) / f"models--{repo.replace('/', '--')}" /
                                                     "snapshots" / revision / rel).as_posix(),
                                       "bytes": (local / rel).stat().st_size,
                                       "sha256": sha256_file(local / rel)} for rel in HF_FILES[name]]}
    manifest = {"schema": "weave_external_assets_v1", "profile": args.profile,
                "assets": assets,
                "python_dependencies": ({"lpips": "0.1.4", "openai_clip_commit": CLIP_SOURCE.rsplit("@", 1)[1],
                                         "lpips_alex_sha256": LPIPS_SHA256}
                                        if args.profile == "full-evaluation" else {})}
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "external_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "EXTERNAL_ASSETS_VERIFIED", "profile": args.profile,
                      "manifest": str(cache / "external_manifest.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
