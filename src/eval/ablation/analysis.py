"""Source-paired summaries for the Stage-A frozen-checkpoint matrices."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.utils.runtime import read_json


def check_eval(path: Path, tasks: list[dict]) -> dict:
    measured = read_json(path)
    rows = measured["rows"]
    expected = [task["task_id"] for task in tasks]
    if [row["task_id"] for row in rows] != expected:
        raise ValueError(f"measured task order mismatch at {path}")
    n_cross = sum(bool(task["is_cross"]) for task in tasks)
    if len(rows) != len(tasks) or measured["n_cross"] != n_cross or measured["n_same"] != len(tasks) - n_cross:
        raise ValueError(f"evaluated row counts mismatch at {path}")
    return measured.get("summary", {"n_total": len(tasks), "n_cross": n_cross,
                                    "n_same": len(tasks) - n_cross})


def factorial_bootstrap(output: Path, level: float, *, n_boot: int = 2000,
                        seed: int = 20261206) -> dict:
    tag = round(level * 100)
    names = {"00": f"a5_correct_s{tag:03d}", "10": f"a5_wrong_p_s{tag:03d}",
             "01": f"a5_wrong_draft_s{tag:03d}", "11": f"a5_wrong_both_s{tag:03d}"}
    rows = {cell: {row["task_id"]: row for row in
                   read_json(output / "measured" / name / "eval.json")["rows"]}
            for cell, name in names.items()}
    task_ids = sorted(rows["00"])
    if len(task_ids) != len(rows["00"]) or any(set(values) != set(task_ids) for values in rows.values()):
        raise ValueError(f"A5 2x2 tasks do not align at s={level}")
    if any([row["task_id"] for row in read_json(output / "measured" / name / "eval.json")["rows"]]
           != [row["task_id"] for row in read_json(output / "measured" / names["00"] / "eval.json")["rows"]]
           for name in names.values()):
        raise ValueError(f"A5 2x2 arms do not share Test750 task row order at s={level}")
    sources: dict[str, dict[str, list[str]]] = {}
    for task_id in task_ids:
        row = rows["00"][task_id]
        groups = sources.setdefault(row["src_stem"], {"cross600": [], "same150": []})
        groups["cross600" if row["is_cross"] else "same150"].append(task_id)
    if not sources:
        raise ValueError(f"A5 factorial bootstrap needs 150 sources, got {len(sources)}")

    source_names = sorted(sources)
    picks = np.random.default_rng(seed).integers(0, len(source_names), (n_boot, len(source_names)))
    result = {"n_sources": len(source_names), "n_boot": n_boot, "seed": seed, "scopes": {}}
    for scope, metrics in (("cross600", ("target_top1", "dino_c", "dino_s", "lpips", "target_margin")),
                           ("same150", ("target_top1",))):
        per_source = []
        for source in source_names:
            ids = sources[source][scope]
            row_effects = []
            for metric in metrics:
                cell = {name: np.asarray([float(rows[name][task][metric]) for task in ids])
                        for name in names}
                row_effects.extend((cell["10"] - cell["00"], cell["01"] - cell["00"],
                                    cell["11"] - cell["10"] - cell["01"] + cell["00"]))
            per_source.append(np.asarray([np.mean(effect) for effect in row_effects], dtype=np.float64))
        per_source = np.stack(per_source)
        draws = per_source[picks].mean(axis=1)
        point = per_source.mean(axis=0)
        effects = {}
        for metric_index, metric in enumerate(metrics):
            effects[metric] = {}
            scale = 100.0 if metric == "target_top1" else 1.0
            for effect_index, effect_name in enumerate(("wrong_p", "wrong_draft", "interaction")):
                column = metric_index * 3 + effect_index
                effects[metric][effect_name] = {
                    "delta": float(point[column] * scale),
                    "ci95": (np.percentile(draws[:, column] * scale, [2.5, 97.5]).tolist()),
                    "scale": "percentage_points" if metric == "target_top1" else "native",
                }
        result["scopes"][scope] = effects
    return result


def matched_content_bootstrap(output: Path, arms: list[dict], *, targets=(.50, .55, .61),
                              n_boot: int = 2000, seed: int = 20261207) -> dict:
    grid = (.60, .85, 1.00, 1.25, 1.50)
    base_names = [f"base_p_s{round(level * 100):03d}" for level in grid]
    curve_names = sorted({arm["name"].rsplit("_s", 1)[0] for arm in arms if arm["family"] == "A4"})
    measured = {name: read_json(output / "measured" / name / "eval.json")["rows"]
                for name in (*base_names, *(f"{curve}_s{round(level * 100):03d}"
                                             for curve in curve_names for level in grid))}
    task_ids = [row["task_id"] for row in measured[base_names[0]]]
    if len(task_ids) != 750 or any([row["task_id"] for row in rows] != task_ids
                                   for rows in measured.values()):
        raise ValueError("A4 source bootstrap requires identical Test750 task order")
    rows_by_name = {name: {row["task_id"]: row for row in rows} for name, rows in measured.items()}
    source_tasks: dict[str, list[str]] = {}
    for row in measured[base_names[0]]:
        if row["is_cross"]:
            source_tasks.setdefault(row["src_stem"], []).append(row["task_id"])
    if len(source_tasks) != 150:
        raise ValueError(f"A4 matched-C bootstrap needs 150 source clusters, got {len(source_tasks)}")

    source_names = sorted(source_tasks)
    source_indices = {source: index for index, source in enumerate(source_names)}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(source_names), (n_boot, len(source_names)))
    variants = ["baseline", *curve_names]
    metrics = ("dino_c", "dino_s", "target_top1", "lpips")
    source_means = np.zeros((len(variants), len(grid), 150, 4), dtype=np.float64)
    for variant_index, variant in enumerate(variants):
        for level_index, level in enumerate(grid):
            arm_name = base_names[level_index] if variant == "baseline" else f"{variant}_s{round(level * 100):03d}"
            table = rows_by_name[arm_name]
            for source, ids in source_tasks.items():
                source_means[variant_index, level_index, source_indices[source]] = [
                    np.mean([table[task_id][metric] for task_id in ids]) for metric in metrics]
    source_means[:, :, :, 2] *= 100
    sampled = np.moveaxis(source_means[:, :, picks].mean(axis=3), 2, 1)
    points = source_means.mean(axis=2)

    def interpolate(curves: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
        content = curves[..., 0]
        delta = np.diff(content, axis=1)
        monotone = np.all(delta > 0, axis=1) | np.all(delta < 0, axis=1)
        hits = ((target >= np.minimum(content[:, :-1], content[:, 1:]))
                & (target <= np.maximum(content[:, :-1], content[:, 1:])))
        valid = monotone & hits.any(axis=1)
        interval = hits.argmax(axis=1)
        row = np.arange(len(curves))
        left, right = curves[row, interval], curves[row, interval + 1]
        span = right[:, 0] - left[:, 0]
        weight = np.divide(target - left[:, 0], span, out=np.full_like(span, .5), where=span != 0)
        return left[:, 1:] * (1 - weight[:, None]) + right[:, 1:] * weight[:, None], valid

    result = {"targets": {}, "source_clusters": len(source_names), "n_boot": n_boot,
              "seed": seed, "grid": list(grid)}
    for target in targets:
        baseline, baseline_valid = interpolate(points[:1], target)
        base_values = {metric: float(value) for metric, value in zip(metrics[1:], baseline[0])} if baseline_valid[0] else None
        result["targets"][f"C={target:.2f}"] = {"baseline": base_values, "arms": {}}
        for index, name in enumerate(curve_names, 1):
            point, point_valid = interpolate(points[index:index + 1], target)
            key = f"C={target:.2f}"
            if not point_valid[0] or base_values is None:
                result["targets"][key]["arms"][name] = {"status": "target_outside_observed_curve"}
                continue
            base_draws, base_valid = interpolate(sampled[0], target)
            arm_draws, arm_valid = interpolate(sampled[index], target)
            valid = base_valid & arm_valid
            delta = arm_draws - base_draws
            estimate = {metric: float(value - base_values[metric])
                        for metric, value in zip(metrics[1:], point[0])}
            if int(valid.sum()) < .95 * n_boot:
                result["targets"][f"C={target:.2f}"]["arms"][name] = {
                    "status": "unstable_source_bootstrap_curves", "estimate": estimate,
                    "valid_bootstraps": int(valid.sum()), "ci95": None,
                }
                continue
            result["targets"][key]["arms"][name] = {
                "status": "ok", "estimate": estimate, "valid_bootstraps": int(valid.sum()),
                "ci95": ({metric: np.percentile(delta[valid, i], [2.5, 97.5]).tolist()
                          for i, metric in enumerate(metrics[1:])} if valid.any() else None),
            }
    return result
