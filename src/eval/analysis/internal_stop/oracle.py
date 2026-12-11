"""Audit checkpoint CSVs and compute retrospective, never online, stopping oracles.

python -m src.eval.analysis.internal_stop.oracle --csv <metrics.csv> \
    --output <data-dir> --figures <figure-dir>
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


IDENTITY = ("group", "arm_or_pair", "eval_tag", "ckpt_name", "weight_type", "knob", "op_name", "ckpt_path")
METRICS = ("all750_bss", "all750_dino_c", "all750_dino_s", "all750_csd_top1",
           "all750_lpips", "all750_margin", "all750_affinity", "all750_clip_s",
           "cross600_dino_c", "cross600_dino_s", "cross600_csd_top1", "cross600_lpips",
           "same150_dino_c", "same150_csd_top1", "cross120_ukiyo_e_top1", "cross120_minimalism_top1")
ARMS = ("E01_pixel8_attempt4", "E06_adv075_frozen", "P00_b64_frozen", "P05_pool25_frozen")
WEIGHTS = ("online", "posthoc_snapshot_ema")
GUARDS = {"all750_dino_c": .01, "same150_dino_c": .01, "same150_csd_top1": .02,
          "cross120_ukiyo_e_top1": .05, "cross120_minimalism_top1": .02}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty result table: {path}")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def grouped(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(groups)


def bss(row: dict) -> float:
    calibrated = (row["all750_dino_c"], (row["all750_dino_s"] - .411641) / .25,
                  (row["all750_csd_top1"] - .20) / .80)
    return -math.log(sum(math.exp(-5 * value) for value in calibrated) / 3) / 5


def dominated(row: dict, others: list[dict], metrics: tuple[str, ...]) -> bool:
    return any(all(other[key] >= row[key] for key in metrics)
               and any(other[key] > row[key] for key in metrics) for other in others)


def guard_ok(row: dict, terminal: dict) -> bool:
    return all(row[key] >= terminal[key] - tolerance - 1e-6 for key, tolerance in GUARDS.items())


def audit_csv(path: Path) -> tuple[list[dict], dict, list[dict]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        raw = list(reader)
    expected = set(IDENTITY) | set(METRICS) | {"step"}
    if set(columns) != expected:
        raise ValueError(f"CSV columns differ: missing={expected-set(columns)} extra={set(columns)-expected}")
    missing = {key: sum(row[key] == "" for row in raw) for key in columns}
    if any(missing.values()):
        raise ValueError(f"missing CSV values: {missing}")
    rows = []
    for index, raw_row in enumerate(raw, start=2):
        row = dict(raw_row)
        row["csv_line"] = index
        row["step"] = int(row["step"])
        for key in METRICS:
            row[key] = float(row[key])
            if not math.isfinite(row[key]):
                raise ValueError(f"nonfinite {key} on CSV line {index}")
            lower = -1 if key == "all750_margin" else 0
            if not lower <= row[key] <= 1:
                raise ValueError(f"out-of-range {key}={row[key]} on CSV line {index}")
        if row["step"] <= 0:
            raise ValueError(f"nonpositive step on CSV line {index}")
        rows.append(row)
    exact = Counter(tuple(row[key] for key in columns) for row in raw)
    identities = Counter(tuple(row[key] for key in (*IDENTITY, "step")) for row in raw)
    repeats = []
    singles = [row for row in rows if row["group"] == "single_arm"]
    for key, same in grouped(singles, ("arm_or_pair", "ckpt_path", "weight_type", "step", "knob")).items():
        if len(same) > 1:
            repeats.append({"arm": key[0], "ckpt_path": key[1], "weight_type": key[2],
                            "step": key[3], "knob": key[4], "evaluations": len(same),
                            "tags": "|".join(row["eval_tag"] for row in same),
                            **{f"range_{metric}": max(row[metric] for row in same) - min(row[metric] for row in same)
                               for metric in METRICS}})
    path_groups = grouped(singles, ("ckpt_path",))
    identity_conflicts = []
    for (checkpoint,), same in path_groups.items():
        identities_here = {(row["arm_or_pair"], row["weight_type"], row["step"]) for row in same}
        if len(identities_here) != 1:
            identity_conflicts.append({"path": checkpoint, "identities": sorted(identities_here)})
    mixed = [same for same in grouped(rows, ("ckpt_path", "knob")).values()
             if len({row["arm_or_pair"] for row in same}) > 1]
    audit = {"input": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "rows": len(rows), "columns": columns, "missing_by_column": missing,
             "exact_duplicate_extra_rows": sum(count - 1 for count in exact.values()),
             "full_identity_duplicate_extra_rows": sum(count - 1 for count in identities.values()),
             "group_counts": dict(Counter(row["group"] for row in rows)),
             "eval_tag_counts": dict(Counter(row["eval_tag"] for row in rows)),
             "single_arm_count": len({row["arm_or_pair"] for row in singles}),
             "single_arm_weight_paths": len(path_groups), "single_arm_path_identity_conflicts": identity_conflicts,
             "paths_with_multiple_knobs": sum(len({row["knob"] for row in same}) > 1 for same in path_groups.values()),
             "checkpoint_bytes_verified": False,
             "path_identity_limit": "Same path across knobs is a metadata identity, not a physical file hash verification.",
             "mixed_pair_path_knob_groups": len(mixed),
             "mixed_pair_limit": "joint_eval/fine_sweep ckpt_path names only P weights; E counterpart differs by arm_or_pair.",
             "repeated_single_arm_path_knob_groups": len(repeats),
             "max_repeat_bss_range": max(row["range_all750_bss"] for row in repeats),
             "bss_formula": "-log(mean(exp(-5*[C,(S-.411641)/.25,(T-.20)/.80])))/5; T is ratio, not percent",
             "bss_max_abs_rounding_error": max(abs(row["all750_bss"] - bss(row)) for row in rows),
             "all750_weighted_c_max_abs_error": max(abs(row["all750_dino_c"] - .8 * row["cross600_dino_c"] - .2 * row["same150_dino_c"]) for row in rows),
             "all750_weighted_top1_max_abs_error": max(abs(row["all750_csd_top1"] - .8 * row["cross600_csd_top1"] - .2 * row["same150_csd_top1"]) for row in rows)}
    return rows, audit, repeats


def trajectories(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    points = [dict(row, source_role="primary_trajectory") for row in rows
              if row["group"] == "single_arm" and row["eval_tag"] == "eval_traj_top4"]
    if {row["arm_or_pair"] for row in points} != set(ARMS):
        raise ValueError("primary trajectory arms changed; review scope before extending analysis")
    knobs = {arm: {row["knob"] for row in points if row["arm_or_pair"] == arm} for arm in ARMS}
    for arm in ARMS:
        terminal = 2800 if arm.startswith("E") else 3500
        for weight in WEIGHTS:
            for knob in knobs[arm]:
                existing = [row for row in points if row["arm_or_pair"] == arm and row["step"] == terminal
                            and row["weight_type"] == weight and row["knob"] == knob]
                if existing:
                    continue
                matches = [row for row in rows if row["group"] == "single_arm" and row["eval_tag"] == "evaluation"
                           and row["arm_or_pair"] == arm and row["step"] == terminal
                           and row["weight_type"] == weight and row["knob"] == knob]
                if len(matches) != 1:
                    raise ValueError(f"missing or ambiguous terminal: {arm} {weight} {knob}")
                points.append(dict(matches[0], source_role="same_run_terminal_extension"))
    points.sort(key=lambda row: (row["arm_or_pair"], row["weight_type"], row["knob"], row["step"]))
    coverage = []
    single_arms = grouped([row for row in rows if row["group"] == "single_arm"], ("arm_or_pair",))
    for (arm,), same in sorted(single_arms.items()):
        steps = sorted({row["step"] for row in same})
        coverage.append({"arm": arm, "component": arm[0], "scored_steps": "|".join(map(str, steps)),
                         "scored_step_count": len(steps), "main_trajectory": arm in ARMS,
                         "coverage": "sparse_intermediate_plus_terminal" if arm in ARMS else "terminal_only",
                         "independent_training_repeats": "unknown; arm identity is the grouping unit"})
    for (arm, weight, knob), same in grouped(points, ("arm_or_pair", "weight_type", "knob")).items():
        expected_steps = {2000, 2500, 2800} if arm.startswith("E") else {2000, 2500, 3000, 3500}
        if {row["step"] for row in same} != expected_steps or len(same) != len(expected_steps):
            raise ValueError(f"incomplete or duplicate series: {arm} {weight} {knob}")
    return points, coverage


def analyze(points: list[dict]) -> dict[str, list[dict]]:
    fixed, tolerances, future, selected, gaps, robust = [], [], [], [], [], []
    series = grouped(points, ("arm_or_pair", "weight_type", "knob"))
    for (arm, weight, knob), same in series.items():
        same.sort(key=lambda row: row["step"])
        terminal, best = same[-1], max(same, key=lambda row: row["all750_bss"])
        top1 = max(same, key=lambda row: row["all750_csd_top1"])
        for row in same:
            row.update(component=arm[0], terminal_step=terminal["step"],
                       observed_best_bss=best["all750_bss"], observed_best_step=best["step"],
                       bss_regret=best["all750_bss"] - row["all750_bss"],
                       step_savings_fraction=1 - row["step"] / terminal["step"],
                       endpoint_guard_pass=guard_ok(row, terminal),
                       pareto_cs=not dominated(row, same, ("all750_dino_c", "all750_dino_s")),
                       pareto_ct=not dominated(row, same, ("all750_dino_c", "all750_csd_top1")),
                       pareto_cst=not dominated(row, same, ("all750_dino_c", "all750_dino_s", "all750_csd_top1")))
            later = [other for other in same if other["step"] > row["step"]]
            for horizon in (400, 800):
                within = [other for other in later if other["step"] <= row["step"] + horizon]
                exact = [other for other in within if other["step"] == row["step"] + horizon]
                future.append({"arm": arm, "component": arm[0], "weight_type": weight, "knob": knob,
                               "step": row["step"], "horizon": horizon, "observed_future_count": len(within),
                               "latest_observed_step_in_window": max((other["step"] for other in within), default=""),
                               "exact_horizon_observed": bool(exact),
                               "beyond_final_observed_step": row["step"] + horizon > terminal["step"],
                               "sampled_future_max_delta_bss": max((other["all750_bss"] - row["all750_bss"] for other in within), default=""),
                               "exact_horizon_delta_bss": exact[0]["all750_bss"] - row["all750_bss"] if exact else "",
                               "best_remaining_observed_delta_bss": max((other["all750_bss"] - row["all750_bss"] for other in later), default=""),
                               "label_status": "exact_horizon" if exact else "sampled_within_window_only" if within else "unobserved",
                               "no_interpolation_or_zero_imputation": True})
        for stop in (2000, 2500, 2800, 3000):
            match = [row for row in same if row["step"] == stop]
            fixed.append({"arm": arm, "component": arm[0], "weight_type": weight, "knob": knob,
                          "requested_stop": stop, "terminal_step": terminal["step"],
                          "status": "observed" if match else "not_observed" if stop < terminal["step"] else "beyond_run_budget",
                          **({key: match[0][key] for key in ("step_savings_fraction", "bss_regret", "all750_bss", "endpoint_guard_pass")}
                             if match else {})})
        for tolerance in (.005, .01):
            for scenario in ("bss_only", "endpoint_guard"):
                accepted = [row for row in same if row["bss_regret"] <= tolerance
                            and (scenario == "bss_only" or row["endpoint_guard_pass"])]
                row = accepted[0]
                tolerances.append({"arm": arm, "component": arm[0], "weight_type": weight, "knob": knob,
                                   "scenario": scenario, "bss_tolerance": tolerance, "oracle_stop_step": row["step"],
                                   "terminal_step": terminal["step"], "step_savings_fraction": row["step_savings_fraction"],
                                   "bss_regret": row["bss_regret"], "oracle_uses_future_labels": True})
        selected.append({"arm": arm, "component": arm[0], "weight_type": weight, "knob": knob,
                         "best_bss_step": best["step"], "best_bss": best["all750_bss"],
                         "terminal_bss": terminal["all750_bss"], "terminal_regret": best["all750_bss"] - terminal["all750_bss"],
                         "top1_best_step": top1["step"], "top1_best_value": top1["all750_csd_top1"],
                         "top1_selection_bss_regret": best["all750_bss"] - top1["all750_bss"],
                         "top1_selection_dino_c_minus_bss_selection": top1["all750_dino_c"] - best["all750_dino_c"],
                         "bss_decrease_intervals": sum(right["all750_bss"] < left["all750_bss"] for left, right in zip(same, same[1:])),
                         "top1_decrease_intervals": sum(right["all750_csd_top1"] < left["all750_csd_top1"] for left, right in zip(same, same[1:])),
                         "end_minus_first_bss": terminal["all750_bss"] - same[0]["all750_bss"],
                         "end_minus_first_dino_c": terminal["all750_dino_c"] - same[0]["all750_dino_c"],
                         "end_minus_first_dino_s": terminal["all750_dino_s"] - same[0]["all750_dino_s"]})
    for (arm, step, knob), same in grouped(points, ("arm_or_pair", "step", "knob")).items():
        by_weight = {row["weight_type"]: row for row in same}
        online, ema = by_weight["online"], by_weight["posthoc_snapshot_ema"]
        gaps.append({"arm": arm, "component": arm[0], "step": step, "knob": knob,
                     **{f"ema_minus_online_{key}": ema[key] - online[key] for key in METRICS}})
    for (arm, weight), same in grouped(points, ("arm_or_pair", "weight_type")).items():
        for row in same:
            row["pareto_cs_across_knobs"] = not dominated(row, same, ("all750_dino_c", "all750_dino_s"))
            row["pareto_ct_across_knobs"] = not dominated(row, same, ("all750_dino_c", "all750_csd_top1"))
            row["pareto_cst_across_knobs"] = not dominated(row, same, ("all750_dino_c", "all750_dino_s", "all750_csd_top1"))
        by_step = grouped(same, ("step",))
        for tolerance in (.005, .01):
            for scenario in ("bss_only", "endpoint_guard"):
                accepted = [step for (step,), observations in sorted(by_step.items())
                            if all(row["bss_regret"] <= tolerance and (scenario == "bss_only" or row["endpoint_guard_pass"])
                                   for row in observations)]
                stop = accepted[0] if accepted else None
                chosen = by_step[(stop,)] if stop is not None else []
                terminal = max(step[0] for step in by_step)
                robust.append({"arm": arm, "component": arm[0], "weight_type": weight,
                               "scenario": scenario, "bss_tolerance": tolerance,
                               "oracle_stop_step": stop, "feasible": stop is not None,
                               "terminal_step": terminal,
                               "step_savings_fraction": 1 - stop / terminal if stop is not None else "",
                               "worst_knob_bss_regret": max((row["bss_regret"] for row in chosen), default=""),
                               "knobs": "|".join(sorted({row["knob"] for row in same})),
                               "oracle_uses_future_labels": True})
    return {"points": points, "fixed_steps": fixed, "tolerances": tolerances, "future_windows": future,
            "selections": selected, "ema_gaps": gaps, "robust_tolerances": robust}


def save_figure(figure, directory: Path, name: str) -> None:
    figure.savefig(directory / f"oracle_{name}.png", dpi=190, bbox_inches="tight")
    figure.savefig(directory / f"oracle_{name}.svg", bbox_inches="tight")
    plt.close(figure)


def plot_results(results: dict, directory: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "figure.facecolor": "white"})
    points = results["points"]
    colors = dict(zip(ARMS, ("#136f8c", "#d46a24", "#327a45", "#8c468c")))
    metrics = ("all750_bss", "all750_dino_c", "all750_dino_s", "all750_csd_top1")
    for component in ("E", "P"):
        figure, axes = plt.subplots(2, 2, figsize=(13, 8))
        subset = [row for row in points if row["component"] == component]
        for (arm, weight, knob), same in grouped(subset, ("arm_or_pair", "weight_type", "knob")).items():
            same.sort(key=lambda row: row["step"])
            label = f"{arm.split('_')[0]} {'online' if weight=='online' else 'snapshot EMA'} {knob}"
            for axis, metric in zip(axes.flat, metrics):
                axis.plot([row["step"] for row in same], [row[metric] * (100 if metric.endswith("top1") else 1) for row in same],
                          color=colors[arm], linestyle="-" if weight == "online" else "--",
                          marker="o" if knob in ("l075", "s100") else "s", linewidth=1.6, markersize=5,
                          alpha=.9 if knob in ("l075", "s100") else .58, label=label)
        for axis, title in zip(axes.flat, ("BSS (higher is better)", "DINO-C", "DINO-S", "CSD Top-1 (%)")):
            axis.set(xlabel="Training step", ylabel=title)
            axis.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8, ncol=2)
        figure.suptitle(f"{component}-Core: sparse observed quality trajectories, two training arms\n"
                        "Strengths and weight tracks share runs; they are not independent training repeats", fontsize=13)
        figure.tight_layout()
        save_figure(figure, directory, f"{component}_quality")
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for col, component in enumerate(("E", "P")):
        same_component = [row for row in results["ema_gaps"] if row["component"] == component]
        for (arm, knob), same in grouped(same_component, ("arm", "knob")).items():
            same.sort(key=lambda row: row["step"])
            for axis, metric, scale in ((axes[0, col], "all750_bss", 1), (axes[1, col], "all750_csd_top1", 100)):
                axis.plot([row["step"] for row in same], [row[f"ema_minus_online_{metric}"] * scale for row in same],
                          color=colors[arm], marker="o" if knob in ("l075", "s100") else "s",
                          linestyle="-" if knob in ("l075", "s100") else "--", label=f"{arm.split('_')[0]} {knob}")
        axes[0, col].set_title(f"{component}: snapshot EMA minus online")
        for axis in axes[:, col]:
            axis.axhline(0, color="black", linewidth=.8)
            axis.grid(alpha=.2)
            axis.set_xlabel("Training step")
            axis.legend(fontsize=8)
    axes[0, 0].set_ylabel("BSS difference")
    axes[1, 0].set_ylabel("Top-1 difference (pp)")
    figure.suptitle("Snapshot EMA is not consistently better; these are paired score differences")
    figure.tight_layout()
    save_figure(figure, directory, "online_ema")
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    for axis, component in zip(axes, ("E", "P")):
        for (arm, weight), same in grouped([row for row in points if row["component"] == component], ("arm_or_pair", "weight_type")).items():
            observations = []
            for (step,), group in grouped(same, ("step",)).items():
                observations.append((100 * group[0]["step_savings_fraction"], max(row["bss_regret"] for row in group), step))
            observations.sort()
            axis.plot([x[0] for x in observations], [x[1] for x in observations],
                      color=colors[arm], linestyle="-" if weight == "online" else "--", marker="o",
                      label=f"{arm.split('_')[0]} {'online' if weight=='online' else 'snapshot EMA'}")
            for savings, regret, step in observations:
                axis.annotate(str(step), (savings, regret), xytext=(3, 4), textcoords="offset points", fontsize=7)
        for tolerance in (.005, .01):
            axis.axhline(tolerance, color="grey", linestyle=":" if tolerance == .005 else "--", linewidth=.9)
        axis.set(title=f"{component}: worst regret across the two scored strengths", xlabel="Training steps saved (%)", ylabel="BSS regret vs best observed at that strength")
        axis.legend(fontsize=8)
        axis.grid(alpha=.2)
    figure.suptitle("Retrospective step savings vs quality loss; no online stopping rule is implied")
    figure.tight_layout()
    save_figure(figure, directory, "savings_regret")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, component in enumerate(("E", "P")):
        subset = [row for row in points if row["component"] == component]
        for (arm, weight, knob), same in grouped(subset, ("arm_or_pair", "weight_type", "knob")).items():
            same.sort(key=lambda row: row["step"])
            for axis, metric, scale in ((axes[0, column], "all750_dino_s", 1),
                                        (axes[1, column], "all750_csd_top1", 100)):
                axis.plot([row["all750_dino_c"] for row in same], [row[metric] * scale for row in same],
                          color=colors[arm], linestyle="-" if weight == "online" else "--",
                          marker="o" if knob in ("l075", "s100") else "s", linewidth=1.4,
                          label=f"{arm.split('_')[0]} {'online' if weight=='online' else 'EMA'} {knob}")
                for row in same:
                    axis.annotate(str(row["step"]), (row["all750_dino_c"], row[metric] * scale),
                                  xytext=(2, 4), textcoords="offset points", fontsize=6, alpha=.8)
        axes[0, column].set_title(f"{component}: content-style trajectories")
        for axis in axes[:, column]:
            axis.grid(alpha=.2)
            axis.set_xlabel("All750 DINO-C (higher is better)")
        axes[0, column].legend(fontsize=7, ncol=2)
    axes[0, 0].set_ylabel("All750 DINO-S")
    axes[1, 0].set_ylabel("All750 CSD Top-1 (%)")
    figure.suptitle("Observed content-style tradeoffs: later steps need not dominate earlier checkpoints")
    figure.tight_layout()
    save_figure(figure, directory, "quality_pareto")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    rows, audit, repeats = audit_csv(args.csv)
    points, coverage = trajectories(rows)
    results = analyze(points)
    audit.update(primary_trajectory_rows=sum(row["source_role"] == "primary_trajectory" for row in points),
                 added_same_run_terminal_rows=sum(row["source_role"] == "same_run_terminal_extension" for row in points),
                 main_trajectory_rows=len(points), main_training_arms=list(ARMS),
                 main_arm_step_pairs=len({(row["arm_or_pair"], row["step"]) for row in points}),
                 main_weight_paths=len({row["ckpt_path"] for row in points}),
                 series_count=len(grouped(points, ("arm_or_pair", "weight_type", "knob"))),
                 inference_knob_limit="Two scored strengths per trajectory; broader final sweeps are not longitudinal data.")
    (args.output / "oracle_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output / "oracle_coverage.csv", coverage)
    write_csv(args.output / "oracle_repeat_scores.csv", repeats)
    for name, table in results.items():
        write_csv(args.output / f"oracle_{name}.csv", table)
    plot_results(results, args.figures)
    summary = {"source_sha256": audit["sha256"], "command": [sys.executable, "-m", "src.eval.analysis.internal_stop.oracle", *sys.argv[1:]],
               "python": platform.python_version(), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
               "cpu_only": True, "checkpoint_loading": False, "gpu_tasks": 0,
               "statistical_unit": "training arm; 2 E + 2 P, seed42 family; no independent-seed confidence intervals",
               "oracle_only": True, "guard_scenario": {"reference": "same series terminal score (future information)", "allowed_drop": GUARDS},
               "future_label_limit": "400/800-step labels require observed future scores. No interpolation; unobserved stays missing.",
               "best_step_by_series": results["selections"], "across_knob_tolerance_oracles": results["robust_tolerances"],
               "ema_summary": {}, "elapsed_seconds": time.perf_counter() - started}
    for component in ("E", "P"):
        gaps = [row for row in results["ema_gaps"] if row["component"] == component]
        values = [row["ema_minus_online_all750_bss"] for row in gaps]
        summary["ema_summary"][component] = {"paired_operating_points": len(gaps), "independent_arms": 2,
                                             "positive_bss_gaps": sum(value > 0 for value in values),
                                             "mean_bss_gap_descriptive": float(np.mean(values)),
                                             "minimum_bss_gap": min(values), "maximum_bss_gap": max(values)}
    (args.output / "oracle_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": audit["rows"], "trajectory_rows": len(points), "arms": 4,
                      "elapsed_seconds": summary["elapsed_seconds"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
