"""Atomically replace WEAVE raw RGB tensors with verified lossless PNG streams."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import stat
import struct
import tempfile
import time

import numpy as np
import torch

from src.utils.raw_batch import PNG_KEY, RawPayload, load_raw_batch, pack_rgb_png


def open_raw_paths(root: Path) -> set[Path]:
    opened = set()
    prefix = str(root) + "/"
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fds = list((proc / "fd").iterdir())
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        for fd in fds:
            try:
                name = os.readlink(fd)
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if name.startswith(prefix) and "/raw/" in name and name.endswith(".pt"):
                opened.add(Path(name))
    return opened


def equivalent(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return (isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride()
                and torch.equal(a.reshape(-1).contiguous().view(torch.uint8),
                                b.reshape(-1).contiguous().view(torch.uint8)))
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and not a.dtype.hasobject and a.dtype == b.dtype and a.shape == b.shape
                and a.tobytes() == b.tobytes())
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, type(a)) and len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return struct.pack("d", a) == struct.pack("d", b)
    return isinstance(a, (type(None), bool, int, str, bytes, torch.dtype, torch.device)) and a == b


def fingerprint(st: os.stat_result) -> tuple:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)


def convert(item):
    path, planned, dry_run, level = item
    row = {"file": str(path)}
    tmp = None
    try:
        st = path.lstat()
        if fingerprint(st) != planned:
            return dict(row, status="changed")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as src:
            if fingerprint(os.fstat(src.fileno())) != planned:
                return dict(row, status="changed")
            data = torch.load(src, map_location="cpu", weights_only=False)
        if not isinstance(data, dict) or "rgb_u8" not in data:
            return dict(row, status="already_png" if isinstance(data, dict) and PNG_KEY in data else "no_rgb")
        if PNG_KEY in data:
            raise ValueError("both RGB formats present")
        rgb = data["rgb_u8"]
        del data["rgb_u8"]
        packed = pack_rgb_png(rgb, level=level)
        row.update(images=len(rgb), rgb_bytes=rgb.numel(), png_bytes=packed["data"].numel(),
                   before=st.st_size, has_latent="z_final" in data)
        if "ids" in data and len(data["ids"]) != len(rgb):
            raise ValueError("ids and RGB batch lengths differ")
        stored = RawPayload(data)
        stored[PNG_KEY] = packed
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.rawpng-", delete=False) as fp:
            tmp = Path(fp.name)
            torch.save(stored, fp)
            fp.flush()
            os.fchmod(fp.fileno(), stat.S_IMODE(st.st_mode))
            os.fsync(fp.fileno())
        checked = load_raw_batch(tmp)
        if not torch.equal(rgb, checked.pop("rgb_u8")):
            raise ValueError("PNG round-trip changed pixels")
        preserved = {key: value for key, value in data.items() if key != PNG_KEY}
        if not equivalent(preserved, checked):
            raise ValueError("non-RGB payload changed")
        after = tmp.stat()
        row.update(after=after.st_size, saved_blocks=(st.st_blocks - after.st_blocks) * 512)
        if after.st_size >= st.st_size or row["saved_blocks"] <= 0:
            return dict(row, status="no_savings")
        if fingerprint(path.lstat()) != planned:
            return dict(row, status="changed")
        if not dry_run:
            os.replace(tmp, path)
        return dict(row, status="verified" if dry_run else "converted")
    except Exception as error:
        return dict(row, status="error", error=f"{type(error).__name__}: {error}")
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--level", type=int, choices=range(1, 10), default=1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-age-seconds", type=int, default=900)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    journal = args.journal.resolve()
    cutoff = time.time() - args.min_age_seconds
    inputs = args.files or sorted(root.rglob("batch_*.pt"))
    if args.workers < 1 or args.min_age_seconds < 0:
        parser.error("invalid worker count or minimum age")
    torch.set_num_threads(1)
    counts = Counter()
    totals = Counter()
    started = time.monotonic()
    journal.parent.mkdir(parents=True, exist_ok=True)
    # One migration per root; file readers can consume either format throughout.
    with (root.parent / ".pack-raw-rgb.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with journal.open("x", encoding="utf-8", buffering=1) as report, ProcessPoolExecutor(args.workers) as pool:
            candidates = []
            for requested in dict.fromkeys(p.absolute() for p in inputs):
                if not requested.is_relative_to(root) or "raw" not in requested.relative_to(root).parts[:-1]:
                    if args.files:
                        parser.error(f"not within a raw directory of {root}: {requested}")
                    continue
                if requested.suffix != ".pt" or not requested.name.startswith("batch_") or requested.resolve() != requested:
                    counts["unsafe_path"] += 1
                    continue
                st = requested.lstat()
                if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_mtime > cutoff or st.st_uid != os.geteuid():
                    counts["protected"] += 1
                    continue
                candidates.append((requested, fingerprint(st), args.dry_run, args.level))
            print(json.dumps({"candidates": len(candidates), "workers": args.workers,
                              "dry_run": args.dry_run}), flush=True)
            finished = 0
            for start in range(0, len(candidates), args.workers * 3):
                opened = open_raw_paths(root)
                group = candidates[start:start + args.workers * 3]
                jobs = []
                for item in group:
                    if item[0] in opened:
                        counts["open"] += 1
                        print(json.dumps({"file": str(item[0]), "status": "open"}), file=report)
                    else:
                        jobs.append(item)
                for row in pool.map(convert, jobs):
                    counts[row["status"]] += 1
                    if row["status"] in {"verified", "converted"}:
                        totals.update({key: row[key] for key in ("images", "rgb_bytes", "png_bytes", "before", "after", "saved_blocks")})
                    print(json.dumps(row, ensure_ascii=False), file=report)
                finished += len(group)
                if finished == len(candidates) or finished // 480 != (finished - len(group)) // 480:
                    print(json.dumps({"checked": finished, "counts": counts, "totals": totals,
                                      "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    print(json.dumps({"done": True, "counts": counts, "totals": totals,
                      "elapsed_s": round(time.monotonic() - started, 1)}), flush=True)
    return bool(counts["error"])


if __name__ == "__main__":
    raise SystemExit(main())
