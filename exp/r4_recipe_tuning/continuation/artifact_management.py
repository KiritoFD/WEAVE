"""Bounded cleanup of reproducible outputs after formal evidence is durable."""
from __future__ import annotations

import json
from pathlib import Path
import shutil


def cleanup_completed_arm(output_root: Path, arm_dir: Path, result: dict) -> dict:
    """Never remove weights, metrics, source assets or paths outside output_root."""
    root, arm = output_root.resolve(), arm_dir.resolve()
    if root == arm or root not in arm.parents or arm_dir.is_symlink():
        raise ValueError("artifact cleanup target must be an arm below the output root")
    evidence = result.get("quality_evidence_paths", [])
    if not evidence:
        evidence = [p["evaluation_path"] for p in result.get("levels", []) if p.get("evaluation_path")]
    # Average arms contain independent nested weight reports.
    if not evidence and result.get("trajectories"):
        evidence = [p for weights in result["trajectories"].values() for value in weights.values()
                    for p in value.get("quality_evidence_paths", [])]
        if not evidence:
            evidence = [level["evaluation_path"] for weights in result["trajectories"].values()
                        for value in weights.values() for level in value.get("levels", [])
                        if level.get("evaluation_path")]
    if not evidence:
        return {"deleted_bytes": 0, "files": [], "reason": "no formal quality evidence"}
    for path in evidence:
        evidence_path=Path(path).resolve()
        if root not in evidence_path.parents:
            raise ValueError(f"cleanup evidence must belong to this output run: {path}")
        data = json.loads(evidence_path.read_text(encoding="utf-8"))
        if tuple(data.get(k) for k in ("n_total", "n_cross", "n_same")) != (750, 600, 150):
            raise ValueError(f"refusing cleanup without full formal evidence: {path}")
    removed, size = [], 0
    raw_dirs=set()
    for path in arm.rglob("*.pt"):
        resolved = path.resolve()
        ancestor=path.parent
        linked_parent=False
        while ancestor != arm:
            if ancestor.is_symlink(): linked_parent=True;break
            ancestor=ancestor.parent
        if linked_parent or path.is_symlink() or root not in resolved.parents:
            continue
        raw_batch = path.name.startswith("batch_") and path.stem[6:].isdigit() and "raw" in path.parts
        periodic = "_resume_step" in path.stem and path.stem.rsplit("_resume_step", 1)[1].isdigit()
        redundant_resume = path.name == "resume.pt" or path.name.endswith("_r4_resume.pt")
        has_final = any(path.parent.glob("*_final_resume.pt")) or any(path.parent.glob("*_full_state.pt"))
        if raw_batch:
            raw_dirs.add(path.parent)
        if raw_batch or ((periodic or redundant_resume) and has_final):
            size += path.stat().st_size
            path.unlink()
            removed.append(str(path.relative_to(root)))
    for raw_dir in sorted(raw_dirs):
        # meta.json describes generated batches; remove the whole intermediate
        # directory after preserving the formal per-task evaluation JSON.
        if raw_dir.is_dir() and not raw_dir.is_symlink() and root in raw_dir.resolve().parents:
            shutil.rmtree(raw_dir)
            removed.append(str(raw_dir.relative_to(root)) + "/")
    return {"deleted_bytes": size, "files": removed, "evidence_files": list(evidence)}


def required_free_bytes(candidate, *, reserve_gib: float) -> int:
    # Includes atomic checkpoint replacement, raw generation and referee outputs.
    working_gib = (8 if candidate.gate == "joint" else 12 if candidate.gate == "weight_evaluation"
                   else 6 if candidate.core == "P" else 3)
    return int((reserve_gib + working_gib) * 1024 ** 3)


def disk_snapshot(path: Path) -> dict:
    ancestor = path.resolve()
    while not ancestor.exists():
        ancestor = ancestor.parent
    usage = shutil.disk_usage(ancestor)
    return {"path": str(ancestor), "free_bytes": usage.free, "total_bytes": usage.total}
