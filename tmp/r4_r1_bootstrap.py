import json
from pathlib import Path

import numpy as np

from src.eval.metrics import enrich_rows


state = json.loads(Path("/root/Workspace/WEAVE/runs/r4_recipe_tuning/queue_state.json").read_text())
canonical_tasks = json.loads(Path("/root/Workspace/WEAVE/eval_protocol/tasks_750.json").read_text())["tasks"]
cross = {row["task_id"]: row["is_cross"] for row in canonical_tasks}
source = {row["task_id"]: row["source_stem"] for row in canonical_tasks}
source_ids = list(dict.fromkeys(source.values()))
source_index = {name: index for index, name in enumerate(source_ids)}
draws = np.random.default_rng(20261130).integers(0, len(source_ids), size=(2000, len(source_ids)))
metrics = ("dino_c", "dino_s", "target_top1", "lpips", "csls_k10")


def load_rows(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    rows = enrich_rows(payload["rows"], require_full=True)
    if len(rows) != 750:
        raise ValueError(f"expected test750, got {len(rows)}: {path}")
    for row in rows:
        task_id = row["task_id"]
        if row["is_cross"] != cross[task_id] or row["src_stem"] != source[task_id]:
            raise ValueError(f"task/source identity mismatch: {task_id}")
    return {row["task_id"]: row for row in rows}


def paired_delta(candidate, baseline):
    if candidate.keys() != baseline.keys():
        raise ValueError("task IDs differ")
    result = {}
    for scope, tasks in (
        ("cross600", [task_id for task_id in candidate if cross[task_id]]),
        ("same150", [task_id for task_id in candidate if not cross[task_id]]),
    ):
        cluster_inverse = np.array([source_index[source[task_id]] for task_id in tasks])
        _, inverse = np.unique(cluster_inverse, return_inverse=True)
        counts = np.bincount(inverse, minlength=len(source_ids))
        denominators = counts[draws].sum(axis=1)
        result[scope] = {}
        for metric in metrics:
            if metric not in candidate[tasks[0]] or metric not in baseline[tasks[0]]:
                continue
            values = np.asarray([
                float(candidate[task_id][metric]) - float(baseline[task_id][metric])
                for task_id in tasks
            ])
            cluster_sums = np.bincount(inverse, weights=values, minlength=len(source_ids))
            sampled = cluster_sums[draws].sum(axis=1) / denominators
            low, high = np.percentile(sampled, [2.5, 97.5])
            result[scope][metric] = {
                "mean": float(values.mean()),
                "ci95": [float(low), float(high)],
                "n": len(tasks),
                "clusters": len(source_ids),
            }
    return result


baseline_entry = state["arms"]["R1-schedule-legacy"]["result"]
baseline = {point["level"]: load_rows(point["evaluation_path"])
            for point in baseline_entry["points"]}
comparisons = {}
for arm_name, entry in state["arms"].items():
    if entry.get("status") != "DONE" or not arm_name.startswith("R1-schedule-"):
        continue
    for point in entry["result"].get("points", []):
        level = point["level"]
        candidate = load_rows(point["evaluation_path"])
        comparisons[f"{arm_name}/{level}"] = {
            "metrics": point["metrics"],
            "schedule": point.get("schedule"),
            "comparison_to_legacy_same_strength": paired_delta(candidate, baseline[level]),
            "evaluation_path": point["evaluation_path"],
        }

print(json.dumps(comparisons, ensure_ascii=False, separators=(",", ":")))
