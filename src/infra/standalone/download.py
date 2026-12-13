"""Download pinned public HELIOS runtime or full referee model assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

TORCH_WEIGHTS = {
    "convnext_tiny-983f1562.pth": ("https://download.pytorch.org/models/convnext_tiny-983f1562.pth",
                                  "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"),
    "vgg16-397923af.pth": ("https://download.pytorch.org/models/vgg16-397923af.pth",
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, destination: Path, expected: str) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256_file(destination) == expected:
        return {"path": destination.as_posix(), "bytes": destination.stat().st_size, "sha256": expected}
    if destination.exists():
        destination.unlink()
    temporary = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
        while block := response.read(8 * 1024 * 1024):
            output.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        temporary.unlink()
        raise ValueError(f"pinned weight SHA-256 mismatch: {url}")
    temporary.replace(destination)
    return {"path": destination.as_posix(), "bytes": destination.stat().st_size, "sha256": expected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=Path("external_assets/eval_cache"))
    parser.add_argument("--profile", choices=("runtime", "full-evaluation"), default="runtime")
    args = parser.parse_args()
    cache = args.cache_root.resolve()
    assets = {name: fetch(url, cache / "torch/hub/checkpoints" / name, digest)
              for name, (url, digest) in TORCH_WEIGHTS.items()}
    if args.profile == "full-evaluation":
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
            assets[name] = {"repo": repo, "revision": revision,
                            "files": [{"path": (Path(parent) / f"models--{repo.replace('/', '--')}" /
                                                     "snapshots" / revision / rel).as_posix(),
                                       "bytes": (local / rel).stat().st_size,
                                       "sha256": sha256_file(local / rel)} for rel in HF_FILES[name]]}
    manifest = {"schema": "weave_external_assets_v1", "profile": args.profile,
                "assets": assets}
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "external_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "EXTERNAL_ASSETS_VERIFIED", "profile": args.profile,
                      "manifest": str(cache / "external_manifest.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
