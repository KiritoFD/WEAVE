"""Transfer only the three reviewed archived RGB directories to 3060 hot storage."""
from __future__ import annotations

import hashlib
import json
import posixpath
from pathlib import Path

import paramiko

from .baseline_rescore import BASE, IMAGES, METHODS, manifest
from .common import ROOT, sha

REMOTE_ROOT = "I:/Latent_Style/WEAVE/docs/performance/images/baselines_D5_512/jpg"
REMOTE_HOST = "100.115.18.62"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mkdirs(sftp, path: str) -> None:
    pending = []
    current = path
    while current and current not in (".", REMOTE_ROOT):
        try:
            sftp.stat(current)
            break
        except FileNotFoundError:
            pending.append(current)
            parent = posixpath.dirname(current)
            # Windows SFTP servers may spell their drive root as ``I:`` rather
            # than ``I:/``; never try mkdir on the drive itself.
            if parent == "I:":
                break
            current = parent
    for directory in reversed(pending):
        sftp.mkdir(directory)


def transfer(methods=("StyleShot", "StyTr2", "AesPA")) -> dict:
    records = []
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(REMOTE_HOST, username="Administrator",
                   key_filename=str(Path.home() / ".ssh" / "id_ed25519"), timeout=15)
    try:
        with client.open_sftp() as sftp:
            _mkdirs(sftp, REMOTE_ROOT)
            for method in methods:
                directory, _, images, missing = manifest(method)
                for item in images:
                    local = directory / item["file"]
                    data = local.read_bytes()
                    digest = _digest(data)
                    if digest != item["sha256"]:
                        raise ValueError(f"Local archived image changed during transfer: {local}")
                    target = posixpath.join(REMOTE_ROOT, METHODS[method], item["file"])
                    _mkdirs(sftp, posixpath.dirname(target))
                    try:
                        with sftp.open(target, "rb") as stream:
                            remote_digest = _digest(stream.read())
                    except FileNotFoundError:
                        remote_digest = None
                    if remote_digest is None:
                        temporary = target + f".uploading.{item['sha256'][:12]}"
                        with sftp.open(temporary, "wb") as stream:
                            stream.write(data)
                        with sftp.open(temporary, "rb") as stream:
                            actual = _digest(stream.read())
                        if actual != digest:
                            raise ValueError(f"Remote staged hash mismatch: {target}")
                        sftp.rename(temporary, target)
                        remote_digest = actual
                    elif remote_digest != digest:
                        raise ValueError(f"Existing 3060 archived image differs; refusing overwrite: {target}")
                    records.append({"method": method, "task_id": item["task_id"],
                                    "file": item["file"], "bytes": len(data), "sha256": digest})
                print({"method": method, "transferred_or_verified": len(images),
                       "missing_archives": len(missing)}, flush=True)
    finally:
        client.close()
    receipt = {"remote_root": REMOTE_ROOT, "files": records,
               "methods": list(methods), "total_bytes": sum(r["bytes"] for r in records)}
    BASE.mkdir(parents=True, exist_ok=True)
    out = BASE / "transfer_3060_verified.json"
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


if __name__ == "__main__":
    result = transfer()
    print("VERIFIED", len(result["files"]), "files", result["total_bytes"], "bytes")
