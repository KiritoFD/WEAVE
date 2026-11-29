"""Copy the current commit's R3 files to the existing 3060 I-drive checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import subprocess
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "I:/Latent_Style/WEAVE"
ALLOWED = ("docs/CLEAVE_PAPER_REVIEW_R3/", "docs/performance/", "exp/paper_evidence/",
           "tests/test_lpips_repair.py", "tests/test_f1_statistics.py", "tests/test_r3_recovery_tools.py")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _commit_files(revision: str) -> list[str]:
    raw = subprocess.check_output(
        ["git", "diff-tree", "--root", "--no-commit-id", "--name-only", "--diff-filter=AM", "-z", "-r", revision],
        cwd=ROOT,
    )
    files = [name.decode("utf-8") for name in raw.split(b"\0") if name]
    if not files:
        raise ValueError(f"Commit contains no files: {revision}")
    for rel in files:
        if not rel.startswith(ALLOWED):
            raise ValueError(f"Refusing to sync non-R3 path: {rel}")
    return files


def _committed_bytes(commit: str, rel: str) -> bytes:
    """Read the selected Git object, independently of uncommitted edits."""
    return subprocess.check_output(["git", "show", f"{commit}:{rel}"], cwd=ROOT)


def sync(revision: str) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", revision], cwd=ROOT, text=True).strip()
    files = _commit_files(commit)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("100.115.18.62", username="Administrator",
                   key_filename=str(Path.home() / ".ssh" / "id_ed25519"), timeout=15)
    records = []
    try:
        with client.open_sftp() as sftp:
            for rel in files:
                data = _committed_bytes(commit, rel)
                remote = posixpath.join(REMOTE, rel)
                parent = posixpath.dirname(remote)
                missing = []
                while parent and parent not in (".", REMOTE):
                    try:
                        sftp.stat(parent)
                        break
                    except FileNotFoundError:
                        missing.append(parent)
                        parent = posixpath.dirname(parent)
                for directory in reversed(missing):
                    sftp.mkdir(directory)
                with sftp.open(remote, "wb") as stream:
                    stream.write(data)
                with sftp.open(remote, "rb") as stream:
                    actual = _sha(stream.read())
                if actual != _sha(data):
                    raise ValueError(f"Remote byte hash mismatch: {rel}")
                records.append({"path": rel, "bytes": len(data), "sha256": actual})
    finally:
        client.close()
    receipt = {"commit": commit, "remote_root": REMOTE, "files": records}
    out = ROOT / "runs/paper_evidence_r3/r3_sync_verified.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args()
    result = sync(args.revision)
    print(f"REMOTE VERIFIED {len(result['files'])} files from {result['commit']}")


if __name__ == "__main__":
    main()
