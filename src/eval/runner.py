"""Process-isolated referee runner and standardized arm summary builder."""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

from src.utils.protocol import STYLES
from src.utils.raw_io import raw_output_identity
from src.utils.runtime import auto_referee_batch, read_json, run_isolated_python, save_json, utc


def _cached_eval_matches(path: Path, task_ids: list[str], output_sha256: str) -> bool:
    if not path.is_file():
        return False
    saved = read_json(path)
    if saved.get("task_ids") != task_ids or saved.get("source_output_sha256") != output_sha256:
        return False
    rows = saved["rows"]
    if len(rows) != len(task_ids) or [row["task_id"] for row in rows] != task_ids:
        return False
    return saved["n_total"] == len(task_ids) and saved["n_cross"] + saved["n_same"] == len(task_ids)


def summarize_measured_arm(arm_name: str, meas_dir: Path | str, *, expected_total: int = 750) -> dict:
    meas_p = Path(meas_dir)
    d = read_json(meas_p / "eval.json")
    rows = d["rows"]
    if d["n_total"] != expected_total or d["n_cross"] + d["n_same"] != expected_total:
        raise ValueError(f"unexpected eval counts in {meas_p}: {d['n_total']}/{d['n_cross']}/{d['n_same']}")
    if len(rows) != expected_total or d.get("task_ids") != [row["task_id"] for row in rows]:
        raise ValueError(f"evaluation task ID manifest mismatch in {meas_p}")
    if expected_total == 750 and (d["n_cross"], d["n_same"]) != (600, 150):
        raise ValueError(f"expected Test750=Cross600+Same150 in {meas_p}")

    def _stats(rs):
        pred_cls = [int(np.argmax(r["csd_scores_5"])) for r in rs]
        clip_s = float(np.mean([r["clip_scores_5"][r["tgt_style_id"]] for r in rs]))
        dino_s = float(np.mean([r["dino_s"] for r in rs]))
        return {
            "n": len(rs),
            "csd_top1": float(np.mean([r["target_top1"] for r in rs])),
            "csd_margin": float(np.mean([r["target_margin"] for r in rs])),
            "dT": float(np.mean([r["dT"] for r in rs])),
            "dino_s": dino_s,
            "clip_s": clip_s,
            "style_affinity": (dino_s + clip_s) / 2.0,
            "dino_c": float(np.mean([r["dino_c"] for r in rs])),
            "lpips": float(np.mean([r["lpips"] for r in rs])),
            "pred_eq_src": float(np.mean([p == r["src_style_id"] for p, r in zip(pred_cls, rs)])),
            "pred_eq_imp": float(np.mean([p == 1 for p in pred_cls])),
        }

    cross_rows = [r for r in rows if r["is_cross"]]
    same_rows = [r for r in rows if not r["is_cross"]]
    return {
        "arm": arm_name,
        "utc": utc(),
        ("cross600" if expected_total == 750 else "cross"): _stats(cross_rows),
        ("same150" if expected_total == 750 else "same"): _stats(same_rows),
        "per_target_cross120": {
            st: _stats([r for r in cross_rows if r["tgt_style_id"] == sid])
            for sid, st in enumerate(STYLES)
        },
    }


def run_measure_batch_subprocess(
    items: list[tuple[Path | str, Path | str, str | None]],
    *,
    device: str = "cuda",
    write_png: bool = False,
    micro_batch: int | None = None,
    force: bool = False,
) -> dict[str, dict]:
    """Measure multiple arms inside ONE isolated subprocess so FeatureStack loads only once."""
    mb = int(micro_batch) if micro_batch is not None else auto_referee_batch(device)
    pending_pairs: list[str] = []
    normalized: list[tuple[Path, Path, str]] = []
    for raw_dir, meas_dir, arm_name in items:
        raw_p, meas_p = Path(raw_dir), Path(meas_dir)
        name = arm_name or raw_p.name
        normalized.append((raw_p, meas_p, name))
        task_ids, output_sha = raw_output_identity(raw_p)
        if len(task_ids) == 750:
            from src.utils.runtime import REPO

            expected = [task["task_id"] for task in read_json(REPO / "eval_protocol/tasks_750.json")["tasks"]]
            if task_ids != expected:
                raise ValueError(f"raw output differs from frozen Test750 ordering: {raw_p}")
        if force or not _cached_eval_matches(meas_p / "eval.json", task_ids, output_sha):
            pending_pairs.append(f"{raw_p}::{meas_p}")

    if pending_pairs:
        args = ["--pairs", *pending_pairs, "--device", device, "--micro-batch", str(mb)]
        if not write_png:
            args.append("--no-png")
        rc = run_isolated_python("src.eval.measure", args)
        if rc != 0:
            raise RuntimeError(f"src.eval.measure --pairs failed (rc={rc})")

    out: dict[str, dict] = {}
    for raw_p, meas_p, name in normalized:
        task_ids, output_sha = raw_output_identity(raw_p)
        if not _cached_eval_matches(meas_p / "eval.json", task_ids, output_sha):
            raise ValueError(f"scorer output does not match current raw manifest: {meas_p / 'eval.json'}")
        summary = summarize_measured_arm(name, meas_p)
        save_json(meas_p / "summary_arm.json", summary)
        out[name] = summary
    return out


def run_measure_subprocess(
    raw_dir: Path | str,
    meas_dir: Path | str,
    *,
    arm_name: str | None = None,
    device: str = "cuda",
    write_png: bool = False,
    micro_batch: int | None = None,
    force: bool = False,
) -> dict:
    raw_p, meas_p = Path(raw_dir), Path(meas_dir)
    name = arm_name or raw_p.name
    return run_measure_batch_subprocess(
        [(raw_p, meas_p, name)],
        device=device,
        write_png=write_png,
        micro_batch=micro_batch,
        force=force,
    )[name]
