"""Copy the committed R3 whitelist to the existing I-drive checkout via SFTP."""
from __future__ import annotations

import hashlib
import json
import posixpath
import subprocess
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "I:/Latent_Style/WEAVE"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    files = subprocess.check_output(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "f6f431c"],
        cwd=ROOT, text=True,
    ).splitlines()
    files += ["exp/paper_evidence/same150.py",
              "docs/CLEAVE_PAPER_REVIEW_R3/evidence/b3_measurements.md",
              "docs/CLEAVE_PAPER_REVIEW_R3/evidence/s3_measurements.md",
              "runs/paper_evidence_r3/s1/capacity_factorial/capacity_anchor_factorial.json",
              "runs/paper_evidence_r3/s1/capacity_factorial/s100/capacity_anchor_factorial.json"]
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("100.115.18.62", username="Administrator",
                   key_filename=str(Path.home()/".ssh/id_ed25519"), timeout=15)
    records = []
    with client.open_sftp() as sftp:
        for rel in dict.fromkeys(files):
            if not rel.startswith(("docs/CLEAVE_PAPER_REVIEW_R3/", "docs/performance/",
                                   "exp/paper_evidence/", "runs/paper_evidence_r3/s1/capacity_factorial/")):
                raise ValueError(rel)
            data = (ROOT/rel).read_bytes()
            remote_path = posixpath.join(REMOTE, rel)
            try:
                with sftp.open(remote_path, "rb") as stream:
                    old = stream.read()
            except FileNotFoundError:
                old = None
            if old != data:
                with sftp.open(remote_path, "wb") as stream:
                    stream.write(data)
            with sftp.open(remote_path, "rb") as stream:
                actual = digest(stream.read())
            if actual != digest(data):
                raise ValueError(f"Remote byte hash mismatch: {rel}")
            records.append({"path": rel, "bytes": len(data), "sha256": actual,
                            "changed": old != data})
    client.close()
    out = ROOT/"runs/paper_evidence_r3/r3_sync_verified.json"
    out.write_text(json.dumps({"remote_root": REMOTE, "files": records}, indent=2),encoding="utf-8")
    print("REMOTE VERIFIED",len(records),"files; changed",sum(r["changed"] for r in records))


if __name__ == "__main__":
    main()
