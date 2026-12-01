"""Small provenance and canonical-task checks for isolated deploy experiments."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def validate_eval(path, tasks):
    saved = read(path)
    ids = [r["task_id"] for r in saved.get("rows", [])]
    expected = [r["task_id"] for r in tasks]
    counts = tuple(saved.get(key) for key in ("n_total", "n_cross", "n_same"))
    if counts != (750, 600, 150) or ids != expected or len(set(ids)) != 750:
        raise ValueError(f"Incomplete or reordered Test750 evaluation: {path}")
    for row, task in zip(saved["rows"], tasks):
        if (bool(row["is_cross"]) != bool(task["is_cross"])
                or row["src_style_id"] != task["source_style_id"]
                or row["tgt_style_id"] != task["target_style_id"]):
            raise ValueError(f"Evaluation task labels differ: {row['task_id']}")
    return saved
