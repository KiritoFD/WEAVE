"""Recompute A2 draw-wise matched-content and A3 Same150 statistics from rows."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import ROOT, read, sha, write
from .scoring import BOOT, SEED, _paired

BASE = ROOT / "runs/paper_evidence_r3/s1"
OUT = ROOT / "docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence"
TASKS_PATH = ROOT / "eval_protocol/tasks_750.json"
METRICS = ("dino_c", "dino_s", "target_top1", "lpips")


def _source_rows(rows: list[dict], task_map: dict[str, dict]) -> list[dict]:
    result = []
    for original in rows:
        task = task_map.get(original.get("task_id"))
        if task is None:
            continue
        if "is_cross" in original and bool(original["is_cross"]) != bool(task["is_cross"]):
            raise ValueError(f"Cross/Same mismatch for {original['task_id']}")
        if "src_stem" in original and original["src_stem"] != task["source_stem"]:
            raise ValueError(f"Source cluster mismatch for {original['task_id']}")
        for field, task_field in (("src_style", "source_style"), ("tgt_style", "target_style")):
            if field in original and original[field] != task[task_field]:
                raise ValueError(f"{field} mismatch for {original['task_id']}")
        row = dict(original)
        row["src_stem"] = task["source_stem"]
        row["is_cross"] = bool(task["is_cross"])
        if "target_top1" not in row and "top1" in row:
            row["target_top1"] = row["top1"]
        result.append(row)
    return result


def _normalize_pack(rows: list[dict], task_map: dict[str, dict]) -> list[dict]:
    normalized = []
    for row in rows:
        r = dict(row)
        if "dino_s" not in r and "bank_dino_s" in r:
            r["dino_s"] = r["bank_dino_s"]
        if "target_top1" not in r and "top1" in r:
            r["target_top1"] = r["top1"]
        normalized.extend(_source_rows([r], task_map))
    return normalized


def _sample_rows_by_source(rows: list[dict], source_draw: np.ndarray) -> list[dict]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_source[row["src_stem"]].append(row)
    return [row for source in source_draw for row in by_source[source]]


def _finite_mean(rows: list[dict], metric: str, draw: np.ndarray) -> float | None:
    sampled = _sample_rows_by_source(rows, draw)
    values = [float(row[metric]) for row in sampled if metric in row and np.isfinite(float(row[metric]))]
    if not values:
        return None
    return float(np.mean(values))


def _branch_rows(task_map: dict[str, dict]) -> dict[str, list[dict]]:
    compact = read(BASE / "input_cache/cleave_rows.json")
    result: dict[str, list[dict]] = {}
    for item in compact:
        projected = _normalize_pack(item.get("rows", []), task_map)
        # Source JSON and digest are the authority; compact cached projections may omit LPIPS.
        source_path = ROOT / item["source"]
        if not source_path.is_file():
            result[item["arm"]] = projected
            continue
        if sha(source_path) != item["sha256"]:
            raise ValueError(f"{item['arm']}: source SHA mismatch: {source_path}")
        pack = read(source_path)
        result[item["arm"]] = _normalize_pack(pack.get("rows", []), task_map)
    return result


def _knob(name: str) -> float:
    token = name.rsplit("_", 1)[-1]
    prefix, digits = token[0], token[1:]
    if prefix not in {"s", "l"} or not digits.isdigit():
        raise ValueError(f"Cannot parse measured knob from {name}")
    return int(digits) / 100.0


def _cluster_means(rows: list[dict], sources: list[str], metric: str,
                   allowed_task_ids: set[str] | None = None) -> np.ndarray | None:
    by_source: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if allowed_task_ids is not None and row["task_id"] not in allowed_task_ids:
            continue
        if metric not in row:
            continue
        value = float(row[metric])
        if np.isfinite(value):
            by_source[row["src_stem"]].append(value)
    if any(source not in by_source for source in sources):
        return None
    return np.asarray([np.mean(by_source[source]) for source in sources], dtype=np.float64)


def _drawwise_matched_content(
    methods: dict[str, list[dict]], task_map: dict[str, dict], sg_rows: list[dict]
) -> dict:
    cross = lambda r: bool(r["is_cross"])
    sg_cross = [r for r in sg_rows if cross(r)]
    target_c = float(np.mean([float(r["dino_c"]) for r in sg_cross]))
    target_s = float(np.mean([float(r["dino_s"]) for r in sg_cross]))
    source_names = sorted({r["source_stem"] for r in task_map.values() if r["is_cross"]})
    branch_names = {"P": [x for x in methods if x.startswith("P8_CLEAVE_Final_")],
                    "E": [x for x in methods if x.startswith("P9_E_A0_")]}
    used = set(branch_names["P"] + branch_names["E"])
    groups = {name: sorted({r["src_stem"] for r in rows if cross(r)}) for name, rows in methods.items() if name in used}
    common = sorted(set(source_names).intersection(*(set(x) for x in groups.values()), {r["src_stem"] for r in sg_cross}))
    if len(common) != 150:
        raise ValueError(f"Expected 150 common source clusters for draw bootstrap, got {len(common)}")

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(common), size=(BOOT, len(common)))

    results = []
    for branch, prefix, knob_key in (("P", "P8_CLEAVE_Final", "s"), ("E", "P9_E_A0", "l")):
        arms = sorted(branch_names[branch], key=_knob)
        if len(arms) < 2:
            continue
        arm_data = {}
        for arm in arms:
            rows = [r for r in methods[arm] if cross(r)]
            task_ids = {r["task_id"] for r in rows}
            # All canonical arms use the same four cross tasks per source; aggregate once into source means.
            metric_arrays = {}
            for metric in METRICS:
                by_source: dict[str, list[float]] = defaultdict(list)
                for row in rows:
                    if metric in row and np.isfinite(float(row[metric])):
                        by_source[row["src_stem"]].append(float(row[metric]))
                if all(source in by_source for source in common):
                    metric_arrays[metric] = np.asarray([np.mean(by_source[source]) for source in common], dtype=np.float64)
            arm_data[arm] = {"knob": _knob(arm), "rows": rows, "task_ids": task_ids, "cluster_metrics": metric_arrays}

        sg_arrays = {}
        for metric in METRICS:
            by_source: dict[str, list[float]] = defaultdict(list)
            for row in sg_cross:
                if metric in row and np.isfinite(float(row[metric])):
                    by_source[row["src_stem"]].append(float(row[metric]))
            if all(source in by_source for source in common):
                sg_arrays[metric] = np.asarray([np.mean(by_source[source]) for source in common], dtype=np.float64)

        intersections = []
        for left, right in zip(arms, arms[1:]):
            left_data, right_data = arm_data[left], arm_data[right]
            common_ids = left_data["task_ids"] & right_data["task_ids"]
            common_ids &= {r["task_id"] for r in sg_cross}
            if not common_ids:
                continue
            common_sources = sorted({task_map[tid]["source_stem"] for tid in common_ids})
            if len(common_sources) != 150:
                raise ValueError(f"{branch} {left}/{right}: expected 150 source clusters, got {len(common_sources)}")
            means = {left: {}, right: {}, "StyleGallery": {}}
            for name, arrays in ((left, left_data["cluster_metrics"]), (right, right_data["cluster_metrics"]), ("StyleGallery", sg_arrays)):
                for metric, arr in arrays.items():
                    means[name][metric] = float(arr.mean())
            if "dino_s" not in means["StyleGallery"]:
                continue
            intersections.append({"left_arm": left, "right_arm": right, "left_knob": left_data["knob"],
                                  "right_knob": right_data["knob"], "common_task_count": len(common_ids),
                                  "common_source_clusters": len(common_sources), "point_means": means,
                                  "dino_c_target": target_c})

        per_metric_draws: dict[str, list[dict]] = {m: [] for m in METRICS}
        unique_metric_draws: dict[str, list[dict]] = {m: [] for m in METRICS}
        draw_intersections = []
        for draw_index, draw_indices in enumerate(draws):
            if "dino_c" not in sg_arrays:
                continue
            sg_c = float(sg_arrays["dino_c"][draw_indices].mean())
            draw_hits = []
            for point in intersections:
                left, right = point["left_arm"], point["right_arm"]
                left_arrays = arm_data[left]["cluster_metrics"]
                right_arrays = arm_data[right]["cluster_metrics"]
                if "dino_c" not in left_arrays or "dino_c" not in right_arrays:
                    continue
                c_left = float(left_arrays["dino_c"][draw_indices].mean())
                c_right = float(right_arrays["dino_c"][draw_indices].mean())
                if (c_left - sg_c) * (c_right - sg_c) > 0 or abs(c_right - c_left) < 1e-12:
                    continue
                weight = (sg_c - c_left) / (c_right - c_left)
                if weight < -1e-9 or weight > 1 + 1e-9:
                    continue
                metric_values: dict[str, float | None] = {}
                for metric in METRICS:
                    if metric not in left_arrays or metric not in right_arrays or metric not in sg_arrays:
                        metric_values[metric] = None
                        continue
                    a = float(left_arrays[metric][draw_indices].mean())
                    b = float(right_arrays[metric][draw_indices].mean())
                    sg = float(sg_arrays[metric][draw_indices].mean())
                    # The C anchor is defined on the same paired task rows for all three methods.
                    interpolated = (1.0 - weight) * a + weight * b
                    metric_values[metric] = interpolated
                    per_metric_draws[metric].append({"draw": draw_index, "left_arm": left, "right_arm": right,
                                                     "weight_on_right": float(weight),
                                                     "value": float(interpolated), "baseline": float(sg),
                                                     "delta": float(interpolated - sg)})
                draw_hits.append({"draw": draw_index, "left_arm": left, "right_arm": right,
                                  "weight_on_right": float(weight), "metrics": metric_values})
            if len(draw_hits) == 1:
                for metric, value in draw_hits[0]["metrics"].items():
                    if value is None:
                        continue
                    # ``metrics`` stores the interpolated scalar. Keep draw and
                    # bracket metadata explicitly for valid-draw and CI accounting.
                    baseline = float(sg_arrays[metric][draw_indices].mean())
                    unique_metric_draws[metric].append({
                        "value": float(value), "baseline": baseline,
                        "delta": float(value - baseline), "draw": draw_index,
                        "left_arm": draw_hits[0]["left_arm"],
                        "right_arm": draw_hits[0]["right_arm"],
                        "weight_on_right": float(draw_hits[0]["weight_on_right"]),
                    })
            draw_intersections.append({"draw": draw_index, "hits": draw_hits})

        summary = {}
        for metric, items in per_metric_draws.items():
            unique = unique_metric_draws[metric]
            deltas = np.asarray([x["delta"] for x in unique], dtype=np.float64)
            summary[metric] = {"valid_draw_count": int(len(deltas)), "valid_draw_ratio": float(len(deltas) / BOOT),
                               "ambiguous_multi_bracket_draws": int(sum(len(x["hits"]) > 1 for x in draw_intersections)),
                               "delta_mean": float(deltas.mean()) if len(deltas) else None,
                               "ci95": [float(x) for x in np.percentile(deltas, [2.5, 97.5])] if len(deltas) else None,
                               "per_bracket": []}
            bracket_keys = sorted({(x["left_arm"], x["right_arm"]) for x in items})
            for left, right in bracket_keys:
                group = [x["delta"] for x in unique if x["left_arm"] == left and x["right_arm"] == right]
                summary[metric]["per_bracket"].append({"left_arm": left, "right_arm": right,
                    "valid_draw_count": len(group), "valid_draw_ratio": len(group) / BOOT,
                    "delta_mean": float(np.mean(group)) if group else None,
                    "ci95": [float(x) for x in np.percentile(group, [2.5, 97.5])] if group else None})

        results.append({"branch": branch, "knob": knob_key, "measured_arms": arms,
                        "measured_adjacent_brackets": intersections, "metrics": summary,
                        "note": "Each bootstrap draw resamples source clusters with duplicate draws preserved. For each draw, only adjacent measured points on this branch are tested; no extrapolation. A bracket's DINO-C weight is shared by all metrics, and each metric is summarized on its actual paired finite rows. No LPIPS value is imputed."})

    return {"schema": "r3_s1_a2_drawwise_matched_content_v1",
            "protocol": "Per-draw source-cluster bootstrap over canonical Cross600 tasks; E and P kept separate; exact task IDs; adjacent measured knob brackets only; no extrapolation.",
            "bootstrap": {"draws": BOOT, "seed": SEED, "source_clusters": 150, "cross_tasks": 600},
            "source_sha256": {"paired_test750": sha(BASE / "paired_test750.json"),
                              "cleave_rows": sha(BASE / "input_cache/cleave_rows.json"),
                              "stylegallery_eval": sha(ROOT / "docs/baseline/StyleGallery/eval_stylegallery.json"),
                              "tasks": sha(TASKS_PATH)},
            "anchor": {"method": "StyleGallery", "metric": "dino_c", "mean": target_c, "dino_s_mean": target_s},
            "branches": results,
            "validity_rule": "A branch-metric draw set is suitable for primary inference only if valid_draw_ratio >= 0.95; bracket-specific ratios are reported.",
            "claim_scope": "Descriptive equal-content interpolation over frozen development test750 rows; not a generated operating point and not independent holdout evidence."}


def _summarize(rows: list[dict], metric: str, *, n_boot: int = BOOT, seed: int = SEED) -> dict:
    values = np.asarray([float(r[metric]) for r in rows], dtype=np.float64)
    clusters = np.asarray([r["src_stem"] for r in rows], dtype=str)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"No finite Same150 values for {metric}")
    names, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(names), size=(n_boot, len(names)))
    means = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {"mean": float(values.mean()), "ci95": [float(x) for x in np.percentile(means, [2.5, 97.5])],
            "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
            "n": int(len(values)), "n_source_clusters": int(len(names)), "bootstrap_draws": n_boot, "seed": seed}


def _checked_a3_eval(path: Path, task_map: dict[str, dict], *, expected_sha: str | None = None,
                     allow_partial: bool = False) -> tuple[list[dict], str]:
    """Validate canonical row identities before selecting a complete Same150."""
    digest = sha(path)
    if expected_sha is not None and digest != expected_sha:
        raise ValueError(f"A3 baseline eval SHA mismatch: {path}")
    pack = read(path)
    rows = pack.get("rows", [])
    ids = [r.get("task_id") for r in rows]
    if len(ids) != len(set(ids)) or not set(ids).issubset(task_map):
        raise ValueError(f"A3 baseline contains duplicate/noncanonical task IDs: {path}")
    required_identity = ("src_stem", "src_style", "tgt_style", "src_style_id", "tgt_style_id")
    for row in rows:
        task = task_map[row["task_id"]]
        missing_identity = [field for field in required_identity if field not in row]
        if missing_identity:
            raise ValueError(f"A3 baseline lacks identity fields {missing_identity} at {row['task_id']}: {path}")
        for field, canonical in (("src_stem", "source_stem"), ("src_style_id", "source_style_id"),
                                 ("tgt_style_id", "target_style_id"), ("src_style", "source_style"),
                                 ("tgt_style", "target_style")):
            if field in row and row[field] != task[canonical]:
                raise ValueError(f"A3 baseline {field} mismatch at {row['task_id']}: {path}")
        if not isinstance(row.get("is_cross"), bool) or row["is_cross"] != task["is_cross"]:
            raise ValueError(f"A3 baseline split mismatch at {row['task_id']}: {path}")
        for metric in ("dino_c", "dino_s", "target_top1", "lpips", "gray_ssim"):
            if metric in row and not np.isfinite(float(row[metric])):
                raise ValueError(f"A3 baseline nonfinite {metric} at {row['task_id']}: {path}")
        if not all(metric in row for metric in ("dino_c", "dino_s", "target_top1", "lpips")):
            raise ValueError(f"A3 baseline requires C/S/Top/LPIPS at {row['task_id']}: {path}")
        if float(row["target_top1"]) not in (0., 1.):
            raise ValueError(f"A3 baseline Top-1 must be binary at {row['task_id']}: {path}")
    for field, expected in (("n_total", len(rows)),
                            ("n_cross", sum(r["is_cross"] for r in rows)),
                            ("n_same", sum(not r["is_cross"] for r in rows))):
        if field in pack and pack[field] != expected:
            raise ValueError(f"A3 baseline {field} differs from observed rows: {path}")
    normalized = _normalize_pack(rows, task_map)
    same = [r for r in normalized if not r["is_cross"]]
    expected_ids = {tid for tid, t in task_map.items() if not t["is_cross"]}
    same_ids = {r["task_id"] for r in same}
    if not same_ids or not same_ids.issubset(expected_ids):
        raise ValueError(f"A3 baseline contains no valid canonical Same tasks: {path}")
    if not allow_partial and (len(same) != 150 or same_ids != expected_ids):
        raise ValueError(f"A3 baseline must contain the exact complete Same150: {path}")
    if allow_partial:
        present_ids = set(ids)
        missing_ids = set(task_map) - present_ids
        missing_sources = {task_map[tid]["source_stem"] for tid in missing_ids}
        expected_missing = {tid for tid, task in task_map.items()
                            if task["source_stem"] in missing_sources}
        if (len(rows) != 745 or len(same) != 149 or
                sum(r["is_cross"] for r in rows) != 596 or
                sum(not r["is_cross"] for r in rows) != 149 or
                len(missing_sources) != 1 or missing_ids != expected_missing or
                len(missing_ids) != 5 or
                sum(not task_map[tid]["is_cross"] for tid in missing_ids) != 1 or
                sum(task_map[tid]["is_cross"] for tid in missing_ids) != 4):
            raise ValueError(f"Partial StyleShot must be exact 745-task coverage with one whole source cluster missing: {path}")
    if sha(path) != digest:
        raise ValueError(f"A3 baseline changed while reading: {path}")
    return normalized, digest


def _a3_same150(task_map: dict[str, dict], baseline_paths: dict | None = None) -> dict:
    expected_ids = {tid for tid, task in task_map.items() if not task["is_cross"]}
    if len(expected_ids) != 150:
        raise ValueError(f"Canonical manifest must contain exactly 150 Same150 task IDs, got {len(expected_ids)}")
    stored = read(BASE / "same150/per_task.json")["rows"]
    stored_by_id = {r["task_id"]: r for r in stored}
    if len(stored_by_id) != len(stored) or set(stored_by_id) != expected_ids:
        raise ValueError("Stored Same150 reconstruction table does not match the canonical task ID set")
    compact = read(BASE / "input_cache/cleave_rows.json")
    arm_sources: dict[str, dict] = {}
    for item in compact:
        path = ROOT / item["source"]
        if not path.is_file():
            rows = _normalize_pack(item.get("rows", []), task_map)
            arm_sources[item["arm"]] = {"rows": rows, "source": f"{BASE.relative_to(ROOT).as_posix()}/input_cache/cleave_rows.json#{item['arm']}",
                                         "sha256": sha(BASE / "input_cache/cleave_rows.json"), "row_level_metrics": ["dino_c", "dino_s", "target_top1"]}
            continue
        if sha(path) != item["sha256"]:
            continue
        pack = read(path)
        rows = _normalize_pack(pack.get("rows", []), task_map)
        arm_sources[item["arm"]] = {"rows": rows, "source": item["source"], "sha256": item["sha256"]}

    extra_paths = {
        "S3_optimized_E_l075": ROOT / "runs/paper_evidence_r3/s3/measured/optimized_e_l075/eval.json",
        "S3_optimized_P_s072": ROOT / "runs/paper_evidence_r3/s3/measured/optimized_p_s072/eval.json",
        "S3_A0TRT_E_l075": ROOT / "runs/paper_evidence_r3/s3/measured/a0trt_e_l075/eval.json",
        "S3_A0TRT_P_s072": ROOT / "runs/paper_evidence_r3/s3/measured/a0trt_p_s072/eval.json",
    }
    baseline_registry = {
        "Qwen-Image-2.1-Turbo": BASE / "input_cache/qwen_eval.json",
        "Hist2Style": ROOT / "docs/baseline/Hist2Style/eval/eval.json",
    }
    baseline_registry.update(baseline_paths or {})
    for arm in ("StyleShot", "StyTr2", "AesPA"):
        path = BASE / "baseline_rescore" / arm / "eval.json"
        if path.is_file() and arm not in baseline_registry:
            baseline_registry[arm] = {"path": path, "allow_partial": arm == "StyleShot"}
    registered_baselines = {}
    for arm, item in baseline_registry.items():
        # Explicit registration supports later baseline_eval files without a scan.
        path = Path(item["path"] if isinstance(item, dict) else item)
        if not path.is_absolute():
            path = ROOT / path
        expected_sha = item.get("sha256") if isinstance(item, dict) else None
        allow_partial = bool(item.get("allow_partial", False)) if isinstance(item, dict) else False
        rows, digest = _checked_a3_eval(path, task_map, expected_sha=expected_sha, allow_partial=allow_partial)
        source = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        arm_sources[arm] = {"rows": rows, "source": source, "sha256": digest,
                            "allow_partial": allow_partial}
        same_ids = {r["task_id"] for r in rows if not r["is_cross"]}
        registered_baselines[arm] = {"path": source, "sha256": digest,
                                     "same150_complete": same_ids == expected_ids, "n_rows": len(rows),
                                     "n_same": len(same_ids), "n_expected_same": len(expected_ids),
                                     "missing_same_task_ids": sorted(expected_ids - same_ids)}
    # Remote S2 score exports preserve exact rows and metric schemas. Locally
    # copied exports are authoritative because their source hashes/task IDs are
    # recorded in s2_validation.json; they are not confused with test pixels.
    for suffix in ("35", "50", "65", "80"):
        path = ROOT / f"runs/paper_evidence_r3/s2/arm{suffix}_score.remote.json"
        if path.is_file():
            registered = read(ROOT / "runs/paper_evidence_r3/s2/s2_validation.json")
            expected_sha = registered["arms"][f"Matched_One_{suffix}"]["metrics_sha256"]
            if sha(path) != expected_sha:
                raise ValueError(f"S2 score export SHA mismatch: {path}")
            extra_paths[f"V36_Matched_One_{suffix}"] = path
    for arm, path in extra_paths.items():
        if path.is_file():
            rows = _normalize_pack(read(path).get("rows", []), task_map)
            arm_sources[arm] = {"rows": rows, "source": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}

    methods: dict[str, list[dict]] = {}
    for arm, item in arm_sources.items():
        rows = [r for r in item["rows"] if not r["is_cross"]]
        ids = [r["task_id"] for r in rows]
        if item.get("allow_partial"):
            if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(expected_ids):
                raise ValueError(f"{arm}: partial baseline has duplicate or noncanonical Same task IDs")
        elif len(ids) != 150 or len(set(ids)) != 150 or set(ids) != expected_ids:
            continue
        methods[arm] = rows
    # Include already scored original-reference V36 and external baseline rows when stored.
    for arm in ("identity", "reconstruction", "StyleGallery"):
        rows = []
        for stored_row in stored:
            block = stored_row.get("metrics", {}).get(arm)
            if block is None:
                continue
            rows.append({"task_id": stored_row["task_id"], "src_stem": stored_row["src_stem"],
                         "is_cross": False, **block})
        if rows:
            rows = _normalize_pack(rows, task_map)
            # The original same150 scorer stored the target prototype score
            # under inst_csd. It is not cosine to the actual reference image.
            # Preserve the source JSON, but withdraw that mislabeled field here.
            for row in rows:
                row.pop("inst_csd", None)
            ids = [r["task_id"] for r in rows]
            if len(ids) != 150 or len(set(ids)) != 150 or set(ids) != expected_ids:
                raise ValueError(f"{arm}: stored Same150 IDs do not match canonical task IDs")
            methods[arm] = rows
    # V36 same-reference tau arms are complete formal arms stored outside this table.
    v36 = ROOT / "runs/paper_evidence_r3/matched_one/matched_one_metrics.json"
    if v36.is_file():
        for arm, item in read(v36).get("arms", {}).items():
            raw = ROOT / "runs/paper_evidence_r3/matched_one/raw" / arm / "score.json"
            if raw.is_file():
                rows = [r for r in _normalize_pack(read(raw)["rows"], task_map) if not r["is_cross"]]
                ids = [r["task_id"] for r in rows]
                if len(ids) == 150 and len(set(ids)) == 150 and set(ids) == expected_ids:
                    methods[f"V36_{arm}"] = rows

    metrics = {}
    paired = []
    for arm, rows in sorted(methods.items()):
        available = {}
        for metric in ("dino_c", "dino_s", "target_top1", "lpips", "gray_ssim", "inst_dino_s", "inst_csd"):
            valid = [r for r in rows if metric in r and np.isfinite(float(r[metric]))]
            if not valid:
                continue
            available[metric] = _summarize(valid, metric)
        metrics[arm] = {"source": arm_sources.get(arm, {}).get("source", "runs/paper_evidence_r3/s1/same150/per_task.json"),
                        "source_sha256": arm_sources.get(arm, {}).get("sha256", sha(BASE / "same150/per_task.json")),
                        "row_count": len(rows), "metrics": available,
                        "expected_same_tasks": 150, "complete_same150": len(rows) == 150,
                        "missing_same_task_ids": sorted(expected_ids - {r["task_id"] for r in rows})}
        if arm == "reconstruction":
            continue
        for metric in ("dino_c", "dino_s", "target_top1", "lpips", "gray_ssim"):
            if not all(metric in r and np.isfinite(float(r[metric])) for r in rows):
                continue
            if not all(metric in r and np.isfinite(float(r[metric])) for r in methods.get("reconstruction", [])):
                continue
            result = _paired(rows, methods["reconstruction"], metric)
            if result.get("n") != len(rows):
                raise ValueError(f"{arm}/{metric}: paired comparison did not cover exact Same150 IDs")
            paired.append({"arm": arm, "baseline": "reconstruction", "metric": metric, **result})

    # Compact tuple schema keeps only identifiers and the two A3 plot measures.
    # ECDFs must use observed rows, never summary quantiles or a reconstructed shape.
    sample_fields = ["task_id", "src_stem", "dino_c", "lpips"]
    sample_rows = {
        arm: [[r["task_id"], r["src_stem"],
               float(r["dino_c"]) if "dino_c" in r and np.isfinite(float(r["dino_c"])) else None,
               float(r["lpips"]) if "lpips" in r and np.isfinite(float(r["lpips"])) else None]
              for r in sorted(rows, key=lambda r: r["task_id"])]
        for arm, rows in methods.items()
    }
    return {"schema": "r3_s1_a3_same150_all_local_formal_arms_v2",
            "protocol": "Canonical Same150 exact task IDs; source-cluster bootstrap; summarize all locally available formal score rows; no SSIM reconstruction for arms without saved RGB or SSIM rows.",
            "bootstrap": {"draws": BOOT, "seed": SEED, "clusters": 150},
            "source_sha256": {"same150_rows": sha(BASE / "same150/per_task.json"),
                              "cleave_rows": sha(BASE / "input_cache/cleave_rows.json"),
                              "tasks": sha(TASKS_PATH)},
            "arms": metrics, "paired_vs_reconstruction": paired,
            "registered_baselines": registered_baselines,
            "sample_rows": {"fields": sample_fields, "arms": sample_rows},
            "sample_rows_note": "Observed task-level values retained from the registered source rows for ECDF; no samples inferred from quantiles or CI endpoints.",
            "coverage_note": f"{len(metrics)} arms and controls use canonical Same task IDs; partial baselines retain exact common IDs and explicit missing-task lists. Missing LPIPS/SSIM remain absent. bank_dino_s aliases dino_s. Stored identity/reconstruction/SG inst_csd is withdrawn: original scorer mislabeled the target prototype score as instance cosine; original JSON preserved. V36 instance cosine comes from verified S2 score exports.",
            "claim_scope": "Closed-set development test750 Same150 fidelity only; not Artist-Holdout."}


def run() -> None:
    task_map = {r["task_id"]: r for r in read(TASKS_PATH)["tasks"]}
    methods = _branch_rows(task_map)
    sg_path = ROOT / "docs/baseline/StyleGallery/eval_stylegallery.json"
    sg_rows = _normalize_pack(read(sg_path)["rows"], task_map)
    a2 = _drawwise_matched_content(methods, task_map, sg_rows)
    a3 = _a3_same150(task_map)
    write(OUT / "a2_matched_content_drawwise_existing.json", a2)
    write(OUT / "a3_same150_all_local_formal_arms.json", a3)
    print(json.dumps({"a2_branches": {x["branch"]: x["metrics"] for x in a2["branches"]},
                      "a3_arms": len(a3["arms"]), "a3_paired_vs_reconstruction": len(a3["paired_vs_reconstruction"])},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
