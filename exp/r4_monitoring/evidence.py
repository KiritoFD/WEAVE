"""Shared, standard-library contracts for canonical test750 evidence."""
from __future__ import annotations

import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_MANIFEST = REPO_ROOT / "eval_protocol/tasks_750.json"
COUNTS = (750, 600, 150)


def canonical_tasks(path: Path = TASK_MANIFEST) -> dict[str, bool]:
    tasks = json.loads(path.read_text(encoding="utf-8-sig"))["tasks"]
    canonical = {task["task_id"]: task["is_cross"] for task in tasks}
    if (len(tasks) != 750 or len(canonical) != 750
            or any(type(value) is not bool for value in canonical.values())
            or sum(canonical.values()) != 600):
        raise ValueError(f"canonical test750 manifest is not 750/600/150: {path}")
    return canonical


def evaluation_file(run_dir: Path, value: str | None) -> Path | None:
    """Resolve original or downloaded evidence, including renamed run roots."""
    if not value:
        return None
    original = Path(value)
    # Prefer the explicitly selected snapshot over stale same-machine paths.
    parts = value.replace("\\", "/").split("/")
    for index in range(len(parts)):
        candidate = run_dir.joinpath(*parts[index:])
        if candidate.is_file():
            return candidate
    return original if original.is_file() else None


def load_rows(path: Path, canonical: dict[str, bool], *,
              require_quality: bool = False) -> list[dict]:
    """Read and validate one evidence file; never coerce task identities."""
    evaluation = json.loads(path.read_text(encoding="utf-8-sig"))
    counts = tuple(evaluation.get(key) for key in ("n_total", "n_cross", "n_same"))
    rows = evaluation.get("rows", [])
    if counts != COUNTS or len(rows) != 750:
        raise ValueError(f"evaluation file does not contain full test750: {path}")
    ids = [row.get("task_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != 750:
        raise ValueError(f"missing or duplicate evaluation task identities: {path}")
    if set(ids) != set(canonical):
        raise ValueError(f"Duplicate or noncanonical evaluation tasks: {path}")
    if (any(type(row.get("is_cross")) is not bool for row in rows)
            or sum(row["is_cross"] for row in rows) != 600):
        raise ValueError(f"evaluation row cross/same classification is not 600/150: {path}")
    if any(row["is_cross"] != canonical[row["task_id"]] for row in rows):
        raise ValueError(f"evaluation cross/same labels differ from canonical test750: {path}")
    if require_quality:
        for row in rows:
            if row.get("top1", row.get("target_top1")) not in (0, 1):
                raise ValueError(f"Missing or invalid per-task Top-1: {path}")
            if not all(type(row.get(key)) in (int, float) and math.isfinite(row[key])
                       for key in ("dino_c", "dino_s")):
                raise ValueError(f"Missing or invalid per-task DINO score: {path}")
    return rows
