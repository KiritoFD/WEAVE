"""CPU-only, arm-held-out exploration of causal training scalars and weight drift.

python -m src.eval.analysis.internal_stop.signals --inputs <snapshot.json> \
  --points <oracle_points.csv> --future-windows <oracle_future_windows.csv> \
  --output <directory> --figures <directory> [--weights <weights_dynamics.csv>]

To refresh the read-only text snapshot, add --host <ssh-alias> --remote-root
<release-root>. No model inference, training, or GPU API is used.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("E01_pixel8_attempt4", "E06_adv075_frozen", "P00_b64_frozen", "P05_pool25_frozen")
LOSSES = {"E": ("lat", "pix"), "P": ("phuber", "st")}
WEIGHTS = ("online", "posthoc_snapshot_ema")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty result table: {path}")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def collect(host: str, root: str, output: Path) -> None:
    # SSH stdin transports code directly and avoids nested shell interpolation.
    settings = json.dumps({"root": root, "arms": ARMS})
    code = "import hashlib,json\nfrom pathlib import Path\nsettings=json.loads(" + repr(settings) + ")\n" + '''
base=Path(settings['root']); runs=base/'code/runs/tuning_24h_seed42'
data={'remote_root':str(base),'arms':{}}
for arm in settings['arms']:
    sub=('e/ecore/'+arm) if arm[0]=='E' else ('p/'+arm)
    logrel='runs/P00_b64_frozen_launch.log' if arm.startswith('P00') else 'runs/queue/'+arm+'.train.log'
    files={'log':base/logrel,'recipe':runs/arm/sub/'recipe.json',
           'config':runs/arm/'config/input.json','status':runs/arm/'status.json',
           'rng':runs/arm/sub/'rng_trace.jsonl'}
    data['arms'][arm]={}
    for key,path in files.items():
        content=path.read_bytes()
        data['arms'][arm][key]={'remote_path':str(path),'sha256':hashlib.sha256(content).hexdigest(),
                                'text':content.decode('utf-8')}
print(json.dumps(data))
'''
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", host, "python3 -"],
                            input=code.encode("utf-8"), capture_output=True, check=True)
    data = json.loads(result.stdout)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def learning_rate(recipe: dict, component: str, step: int) -> float:
    warmup = recipe["warmup_steps"] if component == "E" else recipe["warmup"]
    peak = recipe["lr"]
    floor = peak * recipe["min_lr_ratio"] if component == "E" else recipe["min_lr"]
    if step <= warmup:
        return peak * step / warmup
    phase = (step - warmup) / (recipe["updates"] - warmup)
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * phase))


def relative_improvement(rows: list[dict], key: str) -> float:
    recent = rows[-3:]
    if len(recent) < 3 or any(key not in row for row in recent):
        return math.nan
    steps = np.array([row["step"] for row in recent], dtype=float)
    values = np.array([row[key] for row in recent], dtype=float)
    center = steps - steps.mean()
    denominator = np.mean(np.abs(values))
    if denominator == 0:
        return math.nan
    return float(-400 * np.dot(center, values - values.mean()) / np.dot(center, center) / denominator)


def load_scalars(snapshot: dict) -> tuple[dict, list[dict], list[dict]]:
    by_arm, flat, audit = {}, [], []
    for arm in ARMS:
        entry = snapshot["arms"][arm]
        for key, source in entry.items():
            if hashlib.sha256(source["text"].encode()).hexdigest() != source["sha256"]:
                raise ValueError(f"snapshot SHA differs: {arm}/{key}")
        recipe = json.loads(entry["recipe"]["text"])
        config = json.loads(entry["config"]["text"])
        rng = {int(row["step"]): row for row in map(json.loads, entry["rng"]["text"].splitlines())}
        component = arm[0]
        rows = []
        pattern = re.compile(r"\[" + re.escape(arm) + r"\]\s+(\d+)/(\d+)\s+(.*)")
        for line in entry["log"]["text"].splitlines():
            match = pattern.match(line)
            if match is None or not any(token in line for token in ("lat=", "phuber=")):
                continue
            row = {key: float(value) for key, value in re.findall(r"([A-Za-z_]+)=(-?[\d.]+)", match[3])}
            row.update(arm=arm, component=component, step=int(match[1]), terminal_step=int(match[2]))
            row["lr"] = learning_rate(recipe, component, row["step"])
            row["lr_ratio"] = row["lr"] / recipe["lr"]
            swd = rng[row["step"]]["swd"] if component == "P" else None
            if swd is not None and swd["swd_executed"]:
                row.update({key: swd[key] for key in ("main_grad_norm", "pixel_grad_norm", "pixel_scale")})
                row["pixel_main_grad_ratio"] = swd["pixel_grad_norm"] / swd["main_grad_norm"]
                row["scaled_pixel_main_ratio"] = row["pixel_main_grad_ratio"] * swd["pixel_scale"]
            rows.append(row)
        if len({row["step"] for row in rows}) != len(rows):
            raise ValueError(f"duplicate scalar step: {arm}")
        rows.sort(key=lambda row: row["step"])
        if rows[-1]["step"] != recipe["updates"]:
            raise ValueError(f"training log misses endpoint: {arm}")
        for index, row in enumerate(rows):
            history = rows[:index + 1]
            for key in ("lat", "pix", "adv", "D", "gn", "phuber", "st"):
                if key in row:
                    row[key + "_improvement_400"] = relative_improvement(history, key)
            row["main_loss_improvement_400"] = row[LOSSES[component][0] + "_improvement_400"]
            slopes = [row[key + "_improvement_400"] for key in LOSSES[component]]
            row["multi_loss_abs_slope"] = max(abs(value) for value in slopes)
            recent = np.array([value["gn"] for value in history[-3:]])
            row["grad_norm_cv"] = float(recent.std() / recent.mean())
        by_arm[arm] = rows
        flat.extend(rows)
        core_config = config[component.lower()]
        audit.append({"arm": arm, "component": component, "seed": config["seed"],
                      "shared_init": config["shared_init_dir"], "batch_size": core_config["batch_size"],
                      "micro": core_config["micro"], "scalar_rows": len(rows),
                      "logging_steps": [row["step"] for row in rows], "logging_is_moving_average": False,
                      "recipe_sha256": entry["recipe"]["sha256"], "log_sha256": entry["log"]["sha256"],
                      "rng_sha256": entry["rng"]["sha256"], "pixel_grad_cosine_available": False,
                      "generator_discriminator_separate_grad_norms_available": False})
    return by_arm, flat, audit


def load_points(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["step"] = int(row["step"])
        row["terminal_step"] = int(row["terminal_step"])
        for key in ("all750_bss", "bss_regret", "same150_dino_c", "same150_csd_top1",
                    "cross120_ukiyo_e_top1", "cross120_minimalism_top1"):
            row[key] = float(row[key])
    return rows


def feature_rows(points: list[dict], scalars: dict, dynamics: list[dict], snapshot: dict) -> list[dict]:
    output = []
    for arm, step in sorted({(row["arm_or_pair"], row["step"]) for row in points}):
        prior = [row for row in scalars[arm] if row["step"] <= step]
        row = dict(prior[-1])
        row.update(step=step, last_scalar_step=prior[-1]["step"], scalar_staleness_steps=step - prior[-1]["step"],
                   training_progress=step / prior[-1]["terminal_step"])
        recipe = json.loads(snapshot["arms"][arm]["recipe"]["text"])
        row["lr_ratio"] = learning_rate(recipe, arm[0], step) / recipe["lr"]
        for group in ("global", "conditioning", "output"):
            matches = [value for value in dynamics if value["arm"] == arm and int(value["step"]) <= step
                       and value["group"] == group]
            if not matches:
                continue
            latest = max(matches, key=lambda value: int(value["step"]))
            for field in ("relative_drift", "relative_drift_per_step", "delta_cosine", "ema_gap_relative"):
                if latest[field] != "":
                    row[group + "_" + field] = float(latest[field])
        output.append(row)
    return output


def quality_targets(points: list[dict], windows: Path) -> list[dict]:
    by_series = defaultdict(list)
    for row in points:
        by_series[(row["arm_or_pair"], row["weight_type"], row["knob"])].append(row)
    targets = []
    for (arm, weight, knob), values in by_series.items():
        values.sort(key=lambda row: row["step"])
        for current, future in zip(values, values[1:]):
            targets.append({"arm": arm, "component": arm[0], "weight_type": weight, "knob": knob,
                            "step": current["step"], "target": "next_observed", "horizon": future["step"] - current["step"],
                            "target_end_step": future["step"],
                            "future_delta_bss": future["all750_bss"] - current["all750_bss"]})
    with windows.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["exact_horizon_observed"] == "True":
                targets.append({"arm": row["arm"], "component": row["component"], "weight_type": row["weight_type"],
                                "knob": row["knob"], "step": int(row["step"]), "target": "exact_" + row["horizon"],
                                "horizon": int(row["horizon"]), "target_end_step": int(row["step"]) + int(row["horizon"]),
                                "future_delta_bss": float(row["exact_horizon_delta_bss"])})
    groups = defaultdict(list)
    for row in targets:
        groups[(row["arm"], row["component"], row["weight_type"], row["step"], row["target"], row["horizon"], row["target_end_step"])].append(row)
    output = []
    for key, rows in groups.items():
        gains = [row["future_delta_bss"] for row in rows]
        output.append(dict(zip(("arm", "component", "weight_type", "step", "target", "horizon", "target_end_step"), key),
                           future_delta_bss=float(np.mean(gains)), worst_knob_delta_bss=min(gains),
                           best_knob_delta_bss=max(gains), knobs="|".join(sorted(row["knob"] for row in rows)),
                           n_knobs=len(rows), statistical_unit="arm_time_state; knobs averaged, not independent samples"))
    return output


def held_out_predictions(features: list[dict], targets: list[dict]) -> tuple[list[dict], list[dict]]:
    feature_index = {(row["arm"], row["step"]): row for row in features}
    fields = ["main_loss_improvement_400", "multi_loss_abs_slope", "grad_norm_cv",
              "pixel_main_grad_ratio", "global_relative_drift", "global_ema_gap_relative"]
    models = [("zero_gain", []), ("train_mean", []), ("step", ["training_progress"]), ("lr", ["lr_ratio"])]
    models += [(baseline + "+" + field, [base_field, field]) for baseline, base_field in
               (("step", "training_progress"), ("lr", "lr_ratio")) for field in fields]
    predictions = []
    for component in ("E", "P"):
        arms = [arm for arm in ARMS if arm[0] == component]
        for weight in WEIGHTS:
            all_labels = [row for row in targets if row["component"] == component and row["weight_type"] == weight
                          and row["target"] == "next_observed"]
            for test_arm in arms:
                train = [row for row in all_labels if row["arm"] != test_arm]
                test = [row for row in all_labels if row["arm"] == test_arm]
                for name, columns in models:
                    for test_row in test:
                        # At decision time t, a training label may only use a target endpoint <= t.
                        mature_train = [row for row in train if row["target_end_step"] <= test_row["step"]]
                        mature_states = [feature_index[(row["arm"], row["step"])] for row in mature_train]
                        test_state = feature_index[(test_row["arm"], test_row["step"])]
                        if any(key not in row or not math.isfinite(row[key]) for row in mature_states + [test_state] for key in columns):
                            continue
                        y = np.array([row["future_delta_bss"] for row in mature_train])
                        state = test_state
                        if name in ("zero_gain", "train_mean"):
                            if name == "train_mean" and len(y) == 0:
                                continue
                            value = 0 if name == "zero_gain" else y.mean()
                        else:
                            if len(mature_train) < len(columns) + 1:
                                continue
                            matrix = np.array([[row[column] for column in columns] for row in mature_states])
                            center, scale = matrix.mean(0), matrix.std(0)
                            if np.any(scale == 0):
                                continue
                            x = (matrix - center) / scale
                            beta = np.linalg.solve(x.T @ x + np.eye(len(columns)), x.T @ (y - y.mean()))
                            value = y.mean() + np.dot((np.array([state[column] for column in columns]) - center) / scale, beta)
                        predictions.append({**test_row, "model": name,
                                            "train_arm": next(arm for arm in arms if arm != test_arm),
                                            "train_states": len(mature_train), "latest_training_label_end": max((row["target_end_step"] for row in mature_train), default=None),
                                            "prediction": float(value), "abs_error": abs(float(value) - test_row["future_delta_bss"]),
                                            "ridge_alpha": 1, "hyperparameter_search": False,
                                            "synchronous_prefix": True})
    groups = defaultdict(list)
    for row in predictions:
        groups[(row["component"], row["weight_type"], row["model"])].append(row)
    scores = [{"component": key[0], "weight_type": key[1], "model": key[2], "n_states": len(rows),
               "n_train_arms": len({row["train_arm"] for row in rows}), "mean_mature_train_states": float(np.mean([row["train_states"] for row in rows])),
               "mae": float(np.mean([row["abs_error"] for row in rows])),
               "sign_accuracy": float(np.mean([(row["prediction"] > 0) == (row["future_delta_bss"] > 0) for row in rows])),
               "validation": "leave-one-whole-arm-out; exploratory recipes sharing seed/init"}
              for key, rows in groups.items()]
    score_index = {(row["component"], row["weight_type"], row["model"]): row["mae"] for row in scores}
    for row in scores:
        step = score_index.get((row["component"], row["weight_type"], "step"))
        lr = score_index.get((row["component"], row["weight_type"], "lr"))
        row.update(mae_minus_step=row["mae"] - step if step is not None else None,
                   mae_minus_lr=row["mae"] - lr if lr is not None else None)
    return predictions, scores


def historical_predictions(features: list[dict], targets: list[dict]) -> tuple[list[dict], list[dict]]:
    """Other arms are completed history; the held-out arm contributes no fitted rows."""
    feature_index = {(row["arm"], row["step"]): row for row in features}
    candidates = ("main_loss_improvement_400", "multi_loss_abs_slope", "grad_norm_cv",
                  "pixel_main_grad_ratio", "global_relative_drift", "global_ema_gap_relative")
    models = [("zero_gain", []), ("train_mean", []), ("step", ["training_progress"]), ("lr", ["lr_ratio"])]
    models += [(baseline + "+" + signal, [column, signal]) for baseline, column in
               (("step", "training_progress"), ("lr", "lr_ratio")) for signal in candidates]
    predictions = []
    for component in ("E", "P"):
        for weight in WEIGHTS:
            labels = [row for row in targets if row["component"] == component and row["weight_type"] == weight
                      and row["target"] == "next_observed"]
            arms = sorted({row["arm"] for row in labels})
            for held_out in arms:
                train = [row for row in labels if row["arm"] != held_out]
                if len(train) < 2:
                    continue
                train_states = [feature_index[(row["arm"], row["step"])] for row in train]
                y = np.array([row["future_delta_bss"] for row in train])
                for name, columns in models:
                    if any(key not in state or not math.isfinite(state[key]) for state in train_states for key in columns):
                        continue
                    if columns:
                        matrix = np.array([[state[column] for column in columns] for state in train_states])
                        center, scale = matrix.mean(0), matrix.std(0)
                        if np.any(scale == 0):
                            continue
                        matrix = (matrix - center) / scale
                        beta = np.linalg.solve(matrix.T @ matrix + np.eye(len(columns)), matrix.T @ (y - y.mean()))
                    for test in [row for row in labels if row["arm"] == held_out]:
                        state = feature_index[(held_out, test["step"])]
                        if any(key not in state or not math.isfinite(state[key]) for key in columns):
                            continue
                        value = 0 if name == "zero_gain" else y.mean()
                        if columns:
                            value += np.dot((np.array([state[column] for column in columns]) - center) / scale, beta)
                        predictions.append({**test, "model": name, "prediction": float(value),
                                            "abs_error": abs(float(value) - test["future_delta_bss"]),
                                            "n_train_states": len(train), "n_train_arms": len({row["arm"] for row in train}),
                                            "training_arms": "|".join(sorted({row["arm"] for row in train})),
                                            "latest_training_label_end": max(row["target_end_step"] for row in train),
                                            "held_out_feature_step": test["step"], "ridge_alpha": 1,
                                            "min_train_states": 2, "hyperparameter_search": False,
                                            "validation": "leave-one-whole-arm-out using already completed other-arm history",
                                            "synchronous_prefix": False})
    by_model = defaultdict(dict)
    for row in predictions:
        key = (row["arm"], row["step"], row["target_end_step"])
        by_model[(row["component"], row["weight_type"], row["model"])][key] = row
    scores = []
    for (component, weight, model), values in by_model.items():
        step_rows = by_model[(component, weight, "step")]
        lr_rows = by_model[(component, weight, "lr")]
        eligible = sorted(values.keys() & step_rows.keys() & lr_rows.keys())
        if not eligible:
            continue
        matched = [values[key] for key in eligible]
        mae = float(np.mean([row["abs_error"] for row in matched]))
        step_mae = float(np.mean([step_rows[key]["abs_error"] for key in eligible]))
        lr_mae = float(np.mean([lr_rows[key]["abs_error"] for key in eligible]))
        scores.append({"component": component, "weight_type": weight, "model": model,
                       "n_eligible_heldout_states": len(eligible), "n_heldout_arms": len({key[0] for key in eligible}),
                       "eligible_heldout_keys": "|".join(f"{key[0]}:{key[1]}->{key[2]}" for key in eligible),
                       "mae": mae, "step_mae_same_rows": step_mae, "lr_mae_same_rows": lr_mae,
                       "mae_minus_step_same_rows": mae - step_mae, "mae_minus_lr_same_rows": mae - lr_mae,
                       "sign_accuracy": float(np.mean([(row["prediction"] > 0) == (row["future_delta_bss"] > 0) for row in matched])),
                       "n_train_states_min": min(row["n_train_states"] for row in matched),
                       "n_train_states_max": max(row["n_train_states"] for row in matched),
                       "n_train_arms_per_fit": max(row["n_train_arms"] for row in matched),
                       "ridge_alpha": 1, "min_train_states": 2, "hyperparameter_search": False,
                       "statistical_limit": "one other completed recipe/fit; shared seed42/init; knobs averaged; EMA evaluated separately"})
    return predictions, scores


def stopping_rules(scalars: dict, points: list[dict]) -> list[dict]:
    output = []
    for arm in ARMS:
        states = scalars[arm]
        terminal = states[-1]["terminal_step"]
        rules = [("fixed_" + str(step), None, step) for step in (2000, 2500, 3000, terminal) if step <= terminal]
        rules += [("loss_plateau_" + str(epsilon), "loss", epsilon) for epsilon in (.01, .02)]
        rules += [("multi_plateau_" + str(epsilon), "multi", epsilon) for epsilon in (.01, .02)]
        rules += [("lr25_loss02", "combined", .02)]
        for name, kind, threshold in rules:
            selected, triggered = terminal, False
            streak = 0
            if kind is None:
                selected, triggered = int(threshold), True
            else:
                for row in states:
                    plateau = row["step"] >= 2000 and abs(row["main_loss_improvement_400"]) <= threshold
                    if kind == "multi":
                        plateau = row["step"] >= 2000 and row["multi_loss_abs_slope"] <= threshold
                    if kind == "combined":
                        plateau = plateau and row["lr_ratio"] <= .25
                    streak = streak + 1 if plateau else 0
                    if streak >= 2:
                        selected, triggered = row["step"], True
                        break
            for weight in WEIGHTS:
                series = [row for row in points if row["arm_or_pair"] == arm and row["weight_type"] == weight]
                chosen = [row for row in series if row["step"] == selected]
                return_step = min(row["step"] for row in series if row["step"] >= selected)
                delayed = [row for row in series if row["step"] == return_step]
                output.append({"arm": arm, "component": arm[0], "weight_type": weight, "rule": name,
                               "stop_step": selected, "rule_triggered": triggered,
                               "saved_fraction": 1 - selected / terminal,
                               "exact_stop_quality_observed": bool(chosen),
                               "mean_bss_regret": float(np.mean([row["bss_regret"] for row in chosen])) if chosen else None,
                               "worst_bss_regret": max(row["bss_regret"] for row in chosen) if chosen else None,
                               "endpoint_guard_pass_all_knobs": all(row["endpoint_guard_pass"] == "True" for row in chosen) if chosen else None,
                               "bad_regret_over_01": any(row["bss_regret"] > .01 for row in chosen) if chosen else None,
                               "next_scored_return_step": return_step,
                               "next_scored_return_saved_fraction": 1 - return_step / terminal,
                               "next_scored_return_mean_bss_regret": float(np.mean([row["bss_regret"] for row in delayed])),
                               "next_scored_return_worst_bss_regret": max(row["bss_regret"] for row in delayed),
                               "next_scored_return_guard_pass": all(row["endpoint_guard_pass"] == "True" for row in delayed),
                               "patience_distinct_scalar_observations": 2 if kind is not None else 0,
                               "minimum_stop_step": 2000,
                               "monitoring_grid": "all historical scalar logging times; quality unknown at unscored trigger",
                               "delayed_return_limit": "retrospective score-grid delay, not actual online trigger",
                               "threshold_status": "predeclared research scenarios, no tuning on held-out arm"})
    return output


def figures(features: list[dict], targets: list[dict], scalars: dict, directory: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for component, row_axes in zip(("E", "P"), axes):
        for arm in [arm for arm in ARMS if arm[0] == component]:
            history = scalars[arm]
            row_axes[0].plot([row["step"] for row in history], [row[LOSSES[component][0]] for row in history], "o-", label=arm)
        row_axes[0].set(xlabel="Training step", ylabel="E latent loss" if component == "E" else "P pseudo-Huber loss")
        row_axes[0].legend(fontsize=7)
        for ax, field in zip(row_axes[1:], ("main_loss_improvement_400", "pixel_main_grad_ratio" if component == "P" else "grad_norm_cv")):
            for arm in [arm for arm in ARMS if arm[0] == component]:
                labels = [row for row in targets if row["arm"] == arm and row["weight_type"] == "online" and row["target"] == "next_observed"]
                by_step = {row["step"]: row for row in features if row["arm"] == arm}
                xs, ys = [], []
                for row in labels:
                    xs.append(by_step[row["step"]][field]); ys.append(row["future_delta_bss"])
                    ax.annotate(str(row["step"]), (xs[-1], ys[-1]), fontsize=7)
                ax.plot(xs, ys, "o-", label=arm)
            ax.axhline(0, color="gray", lw=.7)
            ax.set(xlabel=field.replace("_", " "), ylabel="Next observed ΔBSS (knob mean)")
        for ax in row_axes:
            ax.grid(alpha=.2)
    fig.suptitle("Causal internal signals; 2 recipes per core, shared seed/init; next gap 300 or 500 steps")
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(directory / ("signals_internal_future." + extension), dpi=190)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--future-windows", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--host")
    parser.add_argument("--remote-root")
    parser.add_argument("--historical-only", action="store_true",
                        help="Keep synchronous-prefix files intact and write completed-other-arm results only")
    args = parser.parse_args()
    start = time.perf_counter()
    if bool(args.host) != bool(args.remote_root):
        raise ValueError("--host and --remote-root must be supplied together")
    if args.host:
        collect(args.host, args.remote_root, args.inputs)
    snapshot = json.loads(args.inputs.read_text(encoding="utf-8-sig"))
    scalars, flat, audit = load_scalars(snapshot)
    points = load_points(args.points)
    dynamics = []
    if args.weights:
        with args.weights.open(newline="", encoding="utf-8-sig") as stream:
            dynamics = list(csv.DictReader(stream))
    features = feature_rows(points, scalars, dynamics, snapshot)
    targets = quality_targets(points, args.future_windows)
    if args.historical_only:
        historical, historical_scores = historical_predictions(features, targets)
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output / "signals_predictions_historical.csv", historical)
        write_csv(args.output / "signals_model_scores_historical.csv", historical_scores)
        result = {"command": sys.argv, "python": platform.python_version(), "cpu_only": True,
                  "source_sha256": sha256(Path(__file__)), "inputs_sha256": sha256(args.inputs),
                  "points_sha256": sha256(args.points), "future_windows_sha256": sha256(args.future_windows),
                  "weights_sha256": sha256(args.weights) if args.weights else None,
                  "validation": "completed-other-arm historical leave-one-whole-arm-out; target arm features use only t and earlier",
                  "fixed_ridge_alpha": 1, "fixed_min_train_states": 2, "hyperparameter_search": False,
                  "model_forward_or_backward": False, "gpu_tasks": 0,
                  "n_scalar_rows": len(flat), "n_unique_training_time_states": len(features),
                  "prediction_rows": len(historical), "model_score_rows": len(historical_scores),
                  "quality_target": "next observed checkpoint, E300/500 and P500 step gaps; not exact400/800",
                  "comparison": "every candidate versus step/LR on exactly the same held-out row intersection",
                  "statistical_limit": "2 recipes/core, same seed42/common init; train on only one other recipe with E2/P3 origins; no seed generalization",
                  "scores": historical_scores, "wall_seconds": time.perf_counter() - start}
        (args.output / "signals_summary_historical.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"cpu_only": True, "historical_prediction_rows": len(historical), "wall_seconds": result["wall_seconds"]}))
        return
    predictions, scores = held_out_predictions(features, targets)
    rules = stopping_rules(scalars, points)
    args.output.mkdir(parents=True, exist_ok=True); args.figures.mkdir(parents=True, exist_ok=True)
    for name, rows in (("scalars", flat), ("features", features), ("targets", targets),
                       ("predictions", predictions), ("model_scores", scores), ("rules", rules)):
        write_csv(args.output / ("signals_" + name + ".csv"), rows)
    stop_rows = [row for row in rules if row["rule"] == "lr25_loss02" and row["weight_type"] == "online"]
    by_arm = {row["arm"]: row for row in stop_rows}
    if set(by_arm) != set(ARMS):
        raise ValueError("rule trigger audit misses arms")
    assert by_arm["P00_b64_frozen"]["stop_step"] == 3200
    assert by_arm["P05_pool25_frozen"]["stop_step"] == 3200
    assert by_arm["E01_pixel8_attempt4"]["stop_step"] == 2800
    assert by_arm["E06_adv075_frozen"]["stop_step"] == 2800
    assert all(row["exact_stop_quality_observed"] == bool(row["mean_bss_regret"] is not None) for row in rules)
    mature_train_states = [row["train_states"] for row in predictions]
    assert all(row["latest_training_label_end"] is None or row["latest_training_label_end"] <= row["step"]
               for row in predictions)
    figures(features, targets, scalars, args.figures)
    result = {"command": sys.argv, "python": platform.python_version(), "cpu_only": True,
              "model_forward_or_backward": False, "gpu_tasks": 0,
              "inputs_sha256": sha256(args.inputs), "points_sha256": sha256(args.points),
              "future_windows_sha256": sha256(args.future_windows),
              "weights_sha256": sha256(args.weights) if args.weights else None,
              "arms": audit, "n_scalar_rows": len(flat), "n_unique_training_time_states": len(features),
              "quality_targets": {kind: sum(row["target"] == kind for row in targets) for kind in sorted({row["target"] for row in targets})},
              "formula": "relative improvement=-400*OLS_slope(last3logvalues)/mean(abs(last3)); only logstep<=decision t",
              "gradient_ratio_limit": "P scaled SWD/main norm is capped at .25 by construction; cosine and per-loss E gradients absent",
              "validation_limit": "Only 2 E and 2 P recipes, shared seed42/init; next-observed labels are 300/500 steps, not exact400/800; no automatic stopping authorization",
              "ridge_design": "fixed alpha1; synchronous-prefix training labels must mature by test decision step; columns standardized on training arm only; no threshold tuning",
              "validation_support": {"2 E and 2 P recipes only": True, "all_same_seed_and_common_init": True,
                                     "strict_mature_training_state_counts": mature_train_states,
                                     "max_mature_training_states": max(mature_train_states, default=0),
                                     "future_labels_beyond_decision_used": False,
                                     "rule_trigger_steps_online": {arm: by_arm[arm]["stop_step"] for arm in ARMS},
                                     "quality_known_at_trigger": {arm: by_arm[arm]["exact_stop_quality_observed"] for arm in ARMS}},
              "model_scores": scores, "wall_seconds": time.perf_counter() - start}
    (args.output / "signals_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"cpu_only": True, "scalar_rows": len(flat), "states": len(features), "wall_seconds": result["wall_seconds"]}))


if __name__ == "__main__":
    main()
