#!/usr/bin/env python3
"""Preview or execute the exact WEAVE checkpoint cleanup manifest.

The default mode is read-only. No file content is hashed. An execute run
requires every manifest entry to match its recorded inode, mtime, size and
allocated blocks, and requires an explicit confirmation token.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import stat
import sys
from pathlib import Path


DEFAULT_ROOT = Path("/root/Workspace/WEAVE")
CONFIRM_TOKEN = "DELETE_1130_CLEANUP"
ALLOWED_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors"}
PROTECTED_PREFIXES = (
    "runs/r4_recipe_tuning/",
    "runs/r4_day_",
    "runs/",
)
PROTECTED_PARTS = {
    "cache",
    "latents",
    "measured",
    "pools",
    "raw",
    "holdout",
    "calib",
}


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Read-only preview by default; exact checkpoint cleanup on execute."
    )
    parser.add_argument(
        "--plan",
        type=Path,
        default=script_dir.parent / "data" / "checkpoint_cleanup_plan.json",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-token")
    parser.add_argument(
        "--log",
        type=Path,
        default=script_dir.parent / "data" / "checkpoint_cleanup_execution.csv",
    )
    return parser.parse_args()


def validate_manifest_path(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError(f"manifest path must be relative: {relative!r}")

    candidate = (root / relative).resolve(strict=False)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"path escapes WEAVE root: {relative!r}") from exc

    normalized = candidate.relative_to(root).as_posix()
    if not normalized.startswith("runs/"):
        raise ValueError(f"path outside runs/: {normalized}")
    if normalized.startswith(PROTECTED_PREFIXES[:2]):
        raise ValueError(f"active R4 path is protected: {normalized}")

    parts = set(candidate.relative_to(root).parts)
    if parts & PROTECTED_PARTS:
        raise ValueError(f"protected non-checkpoint path: {normalized}")
    if candidate.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"unsupported checkpoint suffix: {normalized}")
    return candidate


def inspect_entry(root: Path, entry: dict) -> dict:
    result = {
        "path": entry["path"],
        "expected_bytes": int(entry["bytes"]),
        "expected_allocated": int(entry["allocated"]),
        "status": "READY",
        "detail": "",
    }
    try:
        path = validate_manifest_path(root, entry["path"])
        file_stat = path.lstat()
    except (OSError, ValueError, KeyError) as exc:
        result.update(status="MISSING_OR_INVALID", detail=str(exc))
        return result

    checks = {
        "regular_file": stat.S_ISREG(file_stat.st_mode),
        "not_symlink": not stat.S_ISLNK(file_stat.st_mode),
        "inode": file_stat.st_ino == int(entry["inode"]),
        "mtime": abs(file_stat.st_mtime - float(entry["mtime"])) <= 0.01,
        "bytes": file_stat.st_size == int(entry["bytes"]),
        "allocated": file_stat.st_blocks * 512 == int(entry["allocated"]),
        "link_count": file_stat.st_nlink == int(entry["nlink"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        result.update(
            status="CHANGED",
            detail=", ".join(failed),
            current_bytes=file_stat.st_size,
            current_allocated=file_stat.st_blocks * 512,
            current_inode=file_stat.st_ino,
            current_mtime=file_stat.st_mtime,
            current_nlink=file_stat.st_nlink,
        )
    return result


def write_log(path: Path, rows: list[dict], before_available: int, after_available: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "action",
                "path",
                "expected_bytes",
                "expected_allocated",
                "before_available_bytes",
                "after_available_bytes",
                "detail",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.get("action", ""),
                    row["path"],
                    row["expected_bytes"],
                    row["expected_allocated"],
                    before_available,
                    after_available,
                    row.get("detail", ""),
                ]
            )


def main() -> int:
    args = parse_args()
    if args.execute:
        raise SystemExit("checkpoint cleanup is disabled for this audit; this script is retained as evidence only")
    root = args.root.resolve()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    entries = plan.get("delete", [])
    if not entries:
        raise SystemExit("cleanup manifest has no delete entries")
    if len({entry["path"] for entry in entries}) != len(entries):
        raise SystemExit("cleanup manifest contains duplicate paths")

    reports = [inspect_entry(root, entry) for entry in entries]
    bad = [row for row in reports if row["status"] != "READY"]
    expected_bytes = sum(row["expected_allocated"] for row in reports)

    print(
        json.dumps(
            {
                "mode": "EXECUTE" if args.execute else "PREVIEW_ONLY",
                "root": str(root),
                "manifest_status": plan.get("status"),
                "entries": len(reports),
                "ready": len(reports) - len(bad),
                "not_ready": len(bad),
                "expected_allocated_bytes": expected_bytes,
                "expected_allocated_gib": round(expected_bytes / 2**30, 3),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    for row in reports:
        print(f"{row['status']:16} {row['expected_allocated']:>12} {row['path']} {row['detail']}")

    if not args.execute:
        return 0 if not bad else 2
    if args.confirm_token != CONFIRM_TOKEN:
        print(f"refusing execute: pass --confirm-token {CONFIRM_TOKEN}", file=sys.stderr)
        return 3
    if bad:
        print("refusing execute: manifest mismatch; no files were deleted", file=sys.stderr)
        return 4

    statvfs_before = os.statvfs(root)
    before_available = statvfs_before.f_bavail * statvfs_before.f_frsize
    deleted: list[dict] = []
    for entry in entries:
        path = validate_manifest_path(root, entry["path"])
        try:
            path.unlink()
            deleted.append({"action": "DELETED", **entry})
        except OSError as exc:
            deleted.append(
                {
                    "action": "FAILED",
                    "path": entry["path"],
                    "expected_bytes": int(entry["bytes"]),
                    "expected_allocated": int(entry["allocated"]),
                    "detail": str(exc),
                }
            )
            break

    statvfs_after = os.statvfs(root)
    after_available = statvfs_after.f_bavail * statvfs_after.f_frsize
    write_log(args.log, deleted, before_available, after_available)
    failed = any(row["action"] == "FAILED" for row in deleted)
    print(
        json.dumps(
            {
                "deleted": sum(row["action"] == "DELETED" for row in deleted),
                "failed": failed,
                "available_delta_bytes": after_available - before_available,
                "log": str(args.log),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 5 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
