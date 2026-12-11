"""Summarize weight drift per LR budget and align it to next observed BSS."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


SCHEDULES = {
    "E": {"peak_lr": 4.5e-4, "warmup_steps": 150, "total_steps": 2800, "min_ratio": 0.08},
    "P": {"peak_lr": 3e-4, "warmup_steps": 200, "total_steps": 3500, "min_lr": 2e-5},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lr_at(core: str, step: int) -> float:
    schedule = SCHEDULES[core]
    if core == "E":
        if step <= schedule["warmup_steps"]:
            return schedule["peak_lr"] * step / schedule["warmup_steps"]
        progress = (step - schedule["warmup_steps"]) / (schedule["total_steps"] - schedule["warmup_steps"])
        ratio = schedule["min_ratio"] + (1 - schedule["min_ratio"]) * (1 + math.cos(math.pi * progress)) / 2
        return schedule["peak_lr"] * ratio
    if step <= schedule["warmup_steps"]:
        return schedule["peak_lr"] * step / schedule["warmup_steps"]
    progress = (step - schedule["warmup_steps"]) / (schedule["total_steps"] - schedule["warmup_steps"])
    return schedule["min_lr"] + (schedule["peak_lr"] - schedule["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    sum_x = sum((value - mean_x) ** 2 for value in x)
    sum_y = sum((value - mean_y) ** 2 for value in y)
    if sum_x == 0 or sum_y == 0:
        return None
    return sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / math.sqrt(sum_x * sum_y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dynamics", type=Path, required=True)
    parser.add_argument("--quality", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.dynamics.open(newline="", encoding="utf-8-sig") as stream:
        dynamics = list(csv.DictReader(stream))
    by_arm_step = {(row["arm"], int(row["step"])): row for row in dynamics
                   if row["group"] == "global" and row["core"] in SCHEDULES}
    if len(by_arm_step) != sum(row["group"] == "global" for row in dynamics):
        raise ValueError("global dynamics must have one row per arm and snapshot step")
    quality_rows = []
    with args.quality.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["source_role"] not in {"primary_trajectory", "same_run_terminal_extension"}:
                continue
            quality_rows.append(row)
    quality_by_state: dict[tuple[str, int], list[float]] = {}
    unique_quality_keys = set()
    for row in quality_rows:
        key = (row["arm_or_pair"], row["weight_type"], row["knob"], int(row["step"]))
        if key in unique_quality_keys:
            raise ValueError(f"duplicate primary quality state: {key}")
        unique_quality_keys.add(key)
        quality_by_state.setdefault((row["arm_or_pair"], int(row["step"])), []).append(float(row["all750_bss"]))
    means = {key: sum(values) / len(values) for key, values in quality_by_state.items()}
    quality_steps = {}
    for (arm, step), value in means.items():
        quality_steps.setdefault(arm, []).append((step, value, len(quality_by_state[(arm, step)])))
    for rows in quality_steps.values():
        rows.sort()
    arm_details = []
    associations = []
    for arm in sorted({key[0] for key in by_arm_step}):
        core = arm[0]
        steps = sorted(step for name, step in by_arm_step if name == arm)
        path_drift = 0.0
        path_budget = 0.0
        per_step = []
        for step in steps:
            row = by_arm_step[(arm, step)]
            previous = int(row["previous_step"]) if row["previous_step"] else None
            lr_sum = sum(lr_at(core, update) for update in range(previous + 1, step + 1)) if previous is not None else None
            drift = float(row["relative_drift"]) if row["relative_drift"] not in ("", "None") else None
            normalized = drift / lr_sum if drift is not None and lr_sum else None
            if previous is not None:
                path_drift += drift
                path_budget += lr_sum
            per_step.append({"step": step, "previous_step": previous, "relative_drift": drift,
                             "lr_sum_for_interval": lr_sum, "relative_drift_per_lr_sum": normalized,
                             "lr_at_step": lr_at(core, step)})
        for step, bss in sorted((s, m) for (a, s), m in means.items() if a == arm):
            current = by_arm_step.get((arm, step))
            if current is None:
                raise ValueError(f"quality step missing weight metrics: {arm} {step}")
            later = [(future_step, future_bss, n) for future_step, future_bss, n in quality_steps[arm] if future_step > step]
            if not later:
                continue
            future_step, future_bss, future_rows = later[0]
            observations = current["step"]
            schedule = SCHEDULES[core]
            if step < 1000:
                path_1000 = None
            else:
                start = step - 1000
                intervals = [by_arm_step.get((arm, boundary)) for boundary in range(start + 100, step + 1, 100)]
                if len(intervals) != 10 or any(item is None for item in intervals):
                    path_1000 = None
                else:
                    path_1000 = sum(float(item["relative_drift"]) for item in intervals)
            lr_budget_1000 = sum(lr_at(core, update) for update in range(step - 999, step + 1)) if step >= 1000 else None
            associated = {"arm": arm, "core": core, "seed": 42, "step": step,
                          "observed_weight_states_in_mean_bss": len(quality_by_state[(arm, step)]),
                          "mean_bss_current": bss, "next_observed_step": future_step,
                          "next_observed_gap": future_step-step, "mean_bss_next": future_bss,
                          "next_observed_delta_bss": future_bss-bss,
                          "n_weight_knob_bss_states_next": future_rows,
                          "global_relative_drift_last100": float(current["relative_drift"]),
                          "lr_sum_last100": per_step[steps.index(step)]["lr_sum_for_interval"],
                          "drift_per_lr_sum_last100": per_step[steps.index(step)]["relative_drift_per_lr_sum"],
                          "global_relative_path_length_last1000": path_1000,
                          "lr_sum_last1000": lr_budget_1000,
                          "path_length_per_lr_sum_last1000": path_1000/lr_budget_1000
                          if path_1000 is not None and lr_budget_1000 else None,
                          "beyond_final_unknown": future_step == schedule["total_steps"] and step == future_step,
                          "association_scope": "one row per arm x decision step; BSS averaged jointly over knob and weight type"}
            associations.append(associated)
        arm_details.append({"arm": arm, "core": core, "schedule": schedule,
                            "cumulative_100_step_relative_path_length": path_drift,
                            "cumulative_lr_sum": path_budget,
                            "trajectory_metrics": per_step})
    descriptive_correlations = []
    for core in ("E", "P"):
        core_rows = [row for row in associations if row["core"] == core]
        for signal in ("global_relative_drift_last100", "drift_per_lr_sum_last100",
                       "global_relative_path_length_last1000", "path_length_per_lr_sum_last1000"):
            descriptive_correlations.append({"core": core, "signal": signal,
                "n_arm_time_states": len(core_rows),
                "independent_arm_count": len({row["arm"] for row in core_rows}),
                "pearson_with_next_observed_delta_bss": pearson(
                    [row[signal] for row in core_rows], [row["next_observed_delta_bss"] for row in core_rows]),
                "interpretation": "descriptive only; repeated timepoints and very small arm count"})
    summary = {"status": "COMPLETE", "inputs": {"dynamics": str(args.dynamics), "dynamics_sha256": sha256(args.dynamics),
               "quality": str(args.quality), "quality_sha256": sha256(args.quality),
               "audit": str(args.audit), "audit_sha256": sha256(args.audit)},
               "lr_schedules": SCHEDULES,
               "formula": {"relative_drift_per_100": "||theta_t-theta_(t-100)|| / ||theta_(t-100)||",
                           "lr_normalized_drift": "relative_drift_per_100 / sum_{k=t-99..t} lr_k",
                           "last1000_path_length": "sum of ten adjacent 100-step relative drift norms; path length, not net endpoint displacement",
                           "quality_association": "next observed mean BSS minus current mean BSS, after averaging weight types and knob values per arm/step"},
               "unique_decision_states": len(associations), "association_rows": associations,
               "descriptive_correlations": descriptive_correlations,
               "arms": arm_details,
               "inference_limits": ["LR is a deterministic function of step under each fixed schedule; LR normalization is descriptive and is not an independent control.",
                                    "Only two recipes per core, all seed 42 and same core initialization; timepoints within arms are correlated.",
                                    "Knob and weight variants are averaged into one arm/step quality value before association and are not counted as independent trials.",
                                    "Next-observed gaps are not uniformly 400 or 800 steps; missing future beyond the terminal checkpoint stays unknown.",
                                    "This summary does not claim predictive lift or validate a stopping threshold."]}
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "unique_decision_states": len(associations), "output": str(args.output)}))


if __name__ == "__main__":
    main()
