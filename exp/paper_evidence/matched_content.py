"""Source-cluster, equal-content comparisons from verified same-reference rows."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .common import ROOT, read, sha, write
from .scoring import BOOT, SEED

BASE = ROOT / "runs/paper_evidence_r3/s2"
METRICS = ("dino_c", "inst_dino_s", "inst_csd", "dino_s", "lpips", "target_top1")
ARMS = tuple(f"Matched_One_{tau}" for tau in ("35", "50", "65", "80"))


def load_comparison():
    """Join only the registered export and its four byte-verified score files."""
    registered = read(BASE / "s2_validation.json")
    path = BASE / "matched_one/matched_one_instance_comparison.json"
    if not path.is_file():
        path = BASE / "matched_one_instance_comparison.remote.json"
    if sha(path) != registered["comparison_sha256"]:
        raise ValueError("S2 comparison export SHA differs from validated original")
    pack = read(path)
    tasks = read(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    task_map = {t["task_id"]: t for t in tasks}
    if len(tasks) != 750 or len(task_map) != 750 or set(pack["output_hashes"]) != set(task_map):
        raise ValueError("Expected exact test750 SG output identity contract")
    baseline = pack["per_task_rows"]
    sg = {r["task_id"]: r for r in baseline}
    if len(baseline) != 750 or set(sg) != set(task_map):
        raise ValueError("SG score rows must contain the exact test750 IDs once")
    for tid, row in sg.items():
        task = task_map[tid]
        if (row["src_stem"] != task["source_stem"]
                or row["is_cross"] != task["is_cross"]
                or row["target_style"] != task["target_style"]
                or pack["source_shas"][tid] != task["source_sha256"]
                or row["output_sha256"] != pack["output_hashes"][tid]
                or row["output_sha256"] != registered["sg_output_sha256"][tid]):
            raise ValueError(f"SG source/split/target/pixel contract mismatch: {tid}")
    arms = {}
    for arm in ARMS:
        score_path = BASE / f"arm{arm.rsplit('_', 1)[1]}_score.remote.json"
        if not score_path.is_file():
            score_path = BASE / "matched_one/raw" / arm / "score.json"
        if sha(score_path) != registered["arms"][arm]["metrics_sha256"]:
            raise ValueError(f"{arm}: original score export SHA differs")
        raw = read(score_path)
        by_id = {r["task_id"]: r for r in raw["rows"]}
        pairs = pack["paired_task_rows"][arm]
        if (len(raw["rows"]) != 750 or set(by_id) != set(task_map)
                or len(pairs) != 750 or {p["task_id"] for p in pairs} != set(task_map)
                or raw["contract"]["references"] != pack["reference_hashes"]):
            raise ValueError(f"{arm}: task/reference coverage mismatch")
        for pair in pairs:
            tid = pair["task_id"]
            task, row = task_map[tid], by_id[tid]
            ref = pack["reference_hashes"][task["target_style"]]
            if (row["src_stem"] != task["source_stem"]
                    or row["is_cross"] != task["is_cross"]
                    or row["tgt_style"] != task["target_style"]
                    or row["ref_id"] != ref["id"]
                    or row["ref_original_sha256"] != ref["sha256"]
                    or pair["src_stem"] != task["source_stem"]
                    or pair["is_cross"] != task["is_cross"]):
                raise ValueError(f"{arm}: original row/reference mapping mismatch: {tid}")
            for metric in METRICS:
                if (pair["v36"][metric] != row[metric]
                        or pair["stylegallery"][metric] != sg[tid][metric]
                        or not np.isfinite(float(row[metric]))
                        or not np.isfinite(float(sg[tid][metric]))):
                    raise ValueError(f"{arm}: paired metric mismatch: {tid}/{metric}")
        arms[arm] = raw["rows"]
    return path, pack, tasks, arms, baseline


def equal_content(arms, baseline, tasks, *, order, metrics=METRICS):
    """Interpolate once per draw on a unique adjacent measured C bracket.

    Multiple brackets are retained as ambiguity, never resolved by metric value.
    Every compared metric must cover the same exact IDs in all measured arms.
    """
    task_map = {t["task_id"]: t for t in tasks}
    ids = sorted(task_map)
    if len(ids) != len(tasks) or not ids:
        raise ValueError("Unique, nonempty canonical task subset required")
    names = sorted({t["source_stem"] for t in tasks})
    by_source = {name: [i for i, tid in enumerate(ids)
                        if task_map[tid]["source_stem"] == name] for name in names}
    if len({len(indices) for indices in by_source.values()}) != 1:
        raise ValueError("Equal cluster sizes required for this canonical protocol")
    grouped = {}
    coverage = {}
    for name, rows in {**arms, "baseline": baseline}.items():
        rows_by_id = {r["task_id"]: r for r in rows}
        if len(rows_by_id) != len(rows) or set(rows_by_id) != set(ids):
            raise ValueError(f"{name}: exact task set required")
        for tid, row in rows_by_id.items():
            task = task_map[tid]
            if row["src_stem"] != task["source_stem"] or bool(row["is_cross"]) != bool(task["is_cross"]):
                raise ValueError(f"{name}: source/split mismatch for {tid}")
        coverage[name] = {}
        grouped[name] = {}
        for metric in metrics:
            valid = [tid for tid in ids if metric in rows_by_id[tid]
                     and np.isfinite(float(rows_by_id[tid][metric]))]
            coverage[name][metric] = len(valid)
            if len(valid) == len(ids):
                values = np.asarray([rows_by_id[tid][metric] for tid in ids], dtype=float)
                grouped[name][metric] = np.asarray([values[by_source[n]].mean() for n in names])
    available = [m for m in metrics if m in grouped['baseline']
                 and any(m in grouped[n] for n in order)]
    if not all('dino_c' in grouped[name] for name in (*order,'baseline')):
        raise ValueError("Complete DINO-C required to establish measured brackets")
    draws = np.random.default_rng(SEED).integers(0, len(names), size=(BOOT, len(names)))
    # Draw zero is the exact point estimate; all subsequent draws are bootstrap.
    samples = [np.arange(len(names)), *draws]
    differences = {m: [] for m in available}
    bracket_counts = Counter()
    ambiguous = missing = 0
    point = None
    for draw_idx, indices in enumerate(samples):
        means = {name: {m: float(v[indices].mean()) for m, v in values.items()}
                 for name, values in grouped.items()}
        anchor = means["baseline"]["dino_c"]
        hits = []
        for left, right in zip(order, order[1:]):
            a, b = means[left]["dino_c"], means[right]["dino_c"]
            if abs(a-b) < 1e-12 or (a-anchor)*(b-anchor) > 0:
                continue
            weight = (anchor-a)/(b-a)
            hits.append((left, right, weight))
        if len(hits) != 1:
            if draw_idx:
                ambiguous += int(len(hits) > 1)
                missing += int(not hits)
            continue
        left, right, weight = hits[0]
        values = {m: (1-weight)*means[left][m] + weight*means[right][m]
                  for m in available if m in means[left] and m in means[right]}
        delta = {m: value-means["baseline"][m] for m,value in values.items()}
        if not draw_idx:
            point = {"left": left, "right": right, "weight_on_right": weight,
                     "baseline": means["baseline"], "interpolated": values, "delta": delta}
            continue
        bracket_counts[(left, right)] += 1
        for metric in values:
            differences[metric].append(delta[metric])
    valid = sum(bracket_counts.values())
    return {
        "n": len(ids), "source_clusters": len(names), "ordered_arms": list(order),
        "point": point, "valid_draws": valid, "valid_draw_ratio": valid/BOOT,
        "ambiguous_draws": ambiguous, "no_bracket_draws": missing,
        "brackets": [{"left": a, "right": b, "draw_count": n}
                     for (a, b), n in sorted(bracket_counts.items())],
        "coverage": coverage,
        "metrics": {metric: {
            "delta_point": point["delta"].get(metric) if point else None,
            "bootstrap_mean": float(np.mean(vals)) if vals else None,
            "ci95": np.percentile(vals, [2.5, 97.5]).tolist() if vals else None,
            "valid_draws": len(vals),
        } for metric, vals in differences.items()},
        "primary_inference_stable": point is not None and valid/BOOT >= .95,
    }


def run():
    path, pack, tasks, arms, baseline = load_comparison()
    result = {
        "schema": "r3_b2_equal_content_instance_v1",
        "protocol": "Canonical development test750; original SG references shared. Source-cluster paired bootstrap, adjacent tau order, shared C weight for all metrics. No extrapolation; unique bracket only.",
        "bootstrap": {"draws": BOOT, "seed": SEED},
        "inputs": {"comparison": path.relative_to(ROOT).as_posix(), "comparison_sha256": sha(path),
                   "validation_sha256": sha(BASE / "s2_validation.json"),
                   "tasks_sha256": sha(ROOT / "eval_protocol/tasks_750.json")},
        "splits": {},
    }
    for split, cross in (("Cross600", True), ("Same150", False), ("All750", None)):
        chosen = [t for t in tasks if cross is None or bool(t["is_cross"]) == cross]
        selected = {t["task_id"] for t in chosen}
        take = lambda rows: [r for r in rows if r["task_id"] in selected]
        result["splits"][split] = equal_content(
            {name: take(rows) for name, rows in arms.items()}, take(baseline), chosen, order=ARMS)
    write(ROOT / "docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b2_equal_content_instance.json", result)
    print({split: {"n": q["n"], "valid_draws": q["valid_draws"], "point": q["point"]}
           for split, q in result["splits"].items()}, flush=True)
    return result


if __name__ == "__main__":
    run()
