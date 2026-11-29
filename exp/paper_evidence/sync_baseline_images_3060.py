"""Transfer only the three reviewed archived RGB directories to 3060 hot storage."""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
import tarfile

from .baseline_rescore import BASE, IMAGES, METHODS, manifest
from .common import ROOT, sha

REMOTE_HOST = os.environ.get("WEAVE_3060_SFTP_HOST", "100.115.18.62")
REMOTE_USER = os.environ.get("WEAVE_3060_SFTP_USER", "Administrator")
_DEFAULT_3060_DRIVE = "I" + ":"
REMOTE_WINDOWS_REPO = PureWindowsPath(os.environ.get(
    "WEAVE_3060_WINDOWS_REPO", f"{_DEFAULT_3060_DRIVE}/Latent_Style/WEAVE"))
REMOTE_POSIX_REPO = PurePosixPath(os.environ.get(
    "WEAVE_3060_POSIX_REPO", str(PurePosixPath("/") / "mnt" / "i" / "Latent_Style" / "WEAVE")))
REMOTE_ROOT = str(REMOTE_WINDOWS_REPO / "docs" / "performance" / "images" /
                  "baselines_D5_512" / "jpg").replace("\\", "/")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mkdirs(sftp, path: str) -> None:
    pending = []
    current = path
    while current and current != ".":
        try:
            sftp.stat(current)
            break
        except FileNotFoundError:
            pending.append(current)
            parent = posixpath.dirname(current)
            # Windows SFTP servers may return a bare drive root; never mkdir it.
            if parent == REMOTE_WINDOWS_REPO.drive:
                break
            current = parent
    for directory in reversed(pending):
        sftp.mkdir(directory)


def transfer(methods=("StyleShot", "StyTr2", "AesPA")) -> dict:
    """Upload once, then verify each original image on the target filesystem."""
    import subprocess
    import paramiko

    BASE.mkdir(parents=True, exist_ok=True)
    archive = BASE / "archived_baseline_rgb.tar"
    records = []
    with tarfile.open(archive, "w") as tar:
        for method in methods:
            directory, _, images, missing = manifest(method)
            for item in images:
                rel = f"{METHODS[method]}/{item['file']}"
                path = directory / item["file"]
                records.append({"method": method, **item, "rel": rel, "bytes": path.stat().st_size})
                tar.add(path, arcname=rel, recursive=False)
    receipt = {"remote_root": REMOTE_ROOT, "files": records,
               "methods": list(methods), "archive_sha256": sha(archive),
               "total_bytes": sum(r["bytes"] for r in records)}
    metadata = BASE / "transfer_manifest.json"
    metadata.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(REMOTE_HOST, username=REMOTE_USER,
                   key_filename=str(Path.home() / ".ssh" / "id_ed25519"), timeout=15)
    try:
        with client.open_sftp() as sftp:
            remote = str(REMOTE_WINDOWS_REPO / "runs" / "paper_evidence_r3" / "s1" /
                         "baseline_rescore").replace("\\", "/")
            _mkdirs(sftp, remote)
            sftp.put(str(archive), remote + "/archived_baseline_rgb.tar")
            sftp.put(str(metadata), remote + "/transfer_manifest.json")
    finally:
        client.close()
    archive.unlink(missing_ok=True)
    metadata.unlink(missing_ok=True)
    windows_root = Path(os.environ.get("WINDIR", str(Path.home().anchor / Path("Windows"))))
    wsl_exe = os.environ.get("WEAVE_3060_WSL_EXE", str(windows_root / "System32" / "wsl.exe"))
    distro = os.environ.get("WEAVE_3060_WSL_DISTRO", "Ubuntu-22.04")
    command = ["ssh", "3060", wsl_exe, "-d", distro,
               "--cd", str(REMOTE_POSIX_REPO), "python3", "-m",
               "exp.paper_evidence.sync_baseline_images_3060", "--unpack"]
    subprocess.run(command, check=True)
    receipt["status"] = "remote_archive_and_each_original_image_verified"
    (BASE / "transfer_3060_verified.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def unpack():
    manifest_path = BASE / "transfer_manifest.json"
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive = BASE / "archived_baseline_rgb.tar"
    if sha(archive) != receipt["archive_sha256"]:
        raise ValueError("Transferred archive SHA mismatch")
    expected = {r["rel"]: r for r in receipt["files"]}
    with tarfile.open(archive) as tar:
        if {m.name for m in tar.getmembers()} != set(expected):
            raise ValueError("Archive members differ from reviewed manifest")
        for member in tar.getmembers():
            item = expected[member.name]
            target = IMAGES / member.name
            if not target.resolve().is_relative_to(IMAGES.resolve()) or not member.isfile():
                raise ValueError(f"Unexpected archive path/type: {member.name}")
            data = tar.extractfile(member).read()
            if _digest(data) != item["sha256"]:
                raise ValueError(f"Archive image SHA mismatch: {member.name}")
            if target.is_file():
                if sha(target) != item["sha256"]:
                    raise ValueError(f"Existing target differs: {target}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if sha(target) != item["sha256"]:
                raise ValueError(f"Target image SHA mismatch: {target}")
    verified = {"remote_root": str(IMAGES), "files": receipt["files"],
                "archive_sha256": receipt["archive_sha256"], "total_bytes": receipt["total_bytes"],
                "status": "remote_archive_and_each_original_image_verified",
                "verified_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
    (BASE / "transfer_3060_verified.json").write_text(json.dumps(verified, indent=2), encoding="utf-8")
    archive.unlink()
    manifest_path.unlink()
    print("VERIFIED ORIGINAL RGB", len(expected), "files", receipt["total_bytes"], "bytes", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unpack", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--method", nargs="+", default=["StyleShot", "StyTr2", "AesPA"],
                        choices=["StyleShot", "StyTr2", "AesPA"])
    args = parser.parse_args()
    if args.unpack:
        unpack()
    elif args.upload:
        result = transfer(tuple(args.method))
        print("VERIFIED", len(result["files"]), "files", result["total_bytes"], "bytes")
    else:
        parser.error("choose --upload or --unpack")
