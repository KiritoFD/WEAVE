"""Export WEAVE filesystem and JSON evidence without treating tensor data as weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path


METRICS = ("dino_c", "dino_s", "csd_top1", "csd_margin", "clip_s", "lpips", "Q")
CONTEXT = ("arm", "run_name", "status", "core", "seed", "step", "updates", "level",
           "weight_type", "config_sha256", "train_min", "peak_vram_gb", "n", "n_total")
FILE_FIELDS = ("relative_path", "bytes", "allocated_bytes", "mtime_ns", "device", "inode",
               "nlink", "sha256", "symlink_target", "family", "kind", "disposition")
RECORD_FIELDS = ("source_json", "json_pointer", "family", "record_kind", *CONTEXT,
                 *METRICS, "cross_n", "same_n", "same_csd_top1", "same_dino_c",
                 "same_lpips", "config_json")
DATA_PARTS = {"raw", "latents", "cached_latents", "images", "measured", "evaluation",
              "data", "datasets", "cache", "pools", "ref_feats", "features"}
WEIGHT_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
RECORD_EXTS = {".json", ".jsonl", ".csv", ".log", ".md", ".txt", ".yaml", ".yml"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_kind(path: Path) -> tuple[str, str]:
    parts = set(path.parts)
    if path.is_symlink():
        return "symlink", "KEEP_LINK"
    if path.suffix.lower() in RECORD_EXTS:
        return "experiment_record", "KEEP_RECORD"
    if parts & DATA_PARTS or path.name.startswith(("features", "batch_")):
        return "data_or_cache", "KEEP_DATA"
    if path.suffix.lower() in WEIGHT_EXTS:
        return "checkpoint_candidate", "REVIEW_CHECKPOINT"
    return "other", "KEEP_DEFAULT"


def write_inventory(root: Path, out: Path) -> dict:
    totals: Counter = Counter()
    counts: Counter = Counter()
    files = []
    unique_inodes = set()
    unique_allocated = 0
    with (out / "files.csv").open("w", newline="", encoding="utf-8-sig", errors="backslashreplace") as stream:
        writer = csv.DictWriter(stream, fieldnames=FILE_FIELDS)
        writer.writeheader()
        for directory, dirs, names in os.walk(root, followlinks=False):
            linked_dirs = [name for name in dirs if (Path(directory) / name).is_symlink()]
            dirs[:] = [name for name in dirs if name not in linked_dirs]
            for name in sorted(names + linked_dirs):
                path = Path(directory) / name
                metadata = path.lstat()
                relative = path.relative_to(root)
                kind, disposition = file_kind(relative)
                link = os.readlink(path) if path.is_symlink() else ""
                allocated = metadata.st_blocks * 512 if hasattr(metadata, "st_blocks") else metadata.st_size
                inode = (metadata.st_dev, metadata.st_ino)
                if inode not in unique_inodes:
                    unique_allocated += allocated
                    unique_inodes.add(inode)
                file_hash = sha256(path) if not link else ""
                writer.writerow(dict(zip(FILE_FIELDS, (
                    relative.as_posix(), metadata.st_size, allocated, metadata.st_mtime_ns, metadata.st_dev,
                    metadata.st_ino, metadata.st_nlink, file_hash, link, relative.parts[0], kind, disposition))))
                totals[kind] += metadata.st_size
                counts[kind] += 1
                if path.suffix.lower() == ".json" and not link:
                    files.append(path)
    return {"file_count": sum(counts.values()), "logical_bytes": sum(totals.values()),
            "unique_allocated_bytes": unique_allocated, "kind_counts": dict(counts),
            "kind_bytes": dict(totals), "json_files": files}


def scalar(value):
    return value if isinstance(value, (str, int, float, bool)) else ""


def records(value, pointer="", inherited=None):
    """Retain source/pointer identity; duplicated report views remain separate evidence rows."""
    context = dict(inherited or {})
    if isinstance(value, dict):
        context.update({key: scalar(value[key]) for key in CONTEXT if key in value})
        if "cross600" in value and isinstance(value["cross600"], dict):
            row = dict(context, record_kind="cross600_summary", json_pointer=pointer)
            cross, same = value["cross600"], value.get("same150", {})
            row.update({key: scalar(cross[key]) for key in METRICS if key in cross})
            row.update(cross_n=cross.get("n", ""), same_n=same.get("n", ""),
                       same_csd_top1=same.get("csd_top1", ""), same_dino_c=same.get("dino_c", ""),
                       same_lpips=same.get("lpips", ""))
            yield row
        elif sum(key in value for key in METRICS) >= 2:
            row = dict(context, record_kind="reported_metric", json_pointer=pointer)
            row.update({key: scalar(value[key]) for key in METRICS if key in value})
            yield row
        elif any(key in value for key in ("status", "train_min", "peak_vram_gb", "updates")):
            yield dict(context, record_kind="run_status_or_config", json_pointer=pointer,
                       config_json=json.dumps({k: v for k, v in value.items()
                                               if isinstance(v, (str, int, float, bool))},
                                              ensure_ascii=True, sort_keys=True))
        for key, child in value.items():
            if key in {"cross600", "same150", "per_target_cross120", "tasks", "loss_curve",
                       "rng_trace", "source_files", "rows"}:
                continue
            yield from records(child, pointer + "/" + str(key), context)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from records(child, pointer + "/" + str(index), context)


def write_records(root: Path, paths: list[Path], out: Path) -> dict:
    count = 0
    errors = []
    with (out / "experiments.csv").open("w", newline="", encoding="utf-8-sig", errors="backslashreplace") as stream:
        writer = csv.DictWriter(stream, fieldnames=RECORD_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for path in sorted(paths):
            relative = path.relative_to(root)
            try:
                value = json.loads(path.read_text(encoding="utf-8-sig"))
            except (UnicodeError, json.JSONDecodeError) as error:
                errors.append({"path": relative.as_posix(), "error": str(error)})
                continue
            for row in records(value):
                writer.writerow(dict(row, source_json=relative.as_posix(), family=relative.parts[0]))
                count += 1
    (out / "json_parse_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    return {"json_file_count": len(paths), "experiment_rows": count, "json_parse_error_count": len(errors)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.runs_root.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Write the inventory outside the scanned runs root")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory must be empty to keep each audit self-contained")
    out.mkdir(parents=True, exist_ok=True)
    summary = write_inventory(root, out)
    paths = summary.pop("json_files")
    summary.update(write_records(root, paths, out))
    receipt_path = out / "SHA256.json"
    summary.update(root=str(root), evidence_semantics="Rows identify source JSON and pointer; report views are not independent runs")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    checksums = {path.name: sha256(path) for path in sorted(out.iterdir())
                 if path.is_file() and path != receipt_path}
    receipt_path.write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
