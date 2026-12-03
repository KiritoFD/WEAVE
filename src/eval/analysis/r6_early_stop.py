"""CPU-only retrospective diagnostics; no model loading or online stop policy."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from pathlib import Path


Q = "cross600_composite_dino_lse"


def spearman(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("rank correlation requires paired observations")
    def ranks(values):
        return [(sum(v < value for v in values) + (sum(v == value for v in values) + 1) / 2)
                for value in values]
    a, b = ranks(x), ranks(y)
    a = [v - fsum(a) / len(a) for v in a]
    b = [v - fsum(b) / len(b) for v in b]
    denominator = sqrt(fsum(v*v for v in a) * fsum(v*v for v in b))
    if denominator == 0:
        raise ValueError("rank correlation is undefined for a constant variable")
    return fsum(u*v for u, v in zip(a, b)) / denominator


def curve_diagnostics(curve: dict) -> dict:
    series = {}
    for checkpoint in curve["checkpoints"]:
        if (checkpoint["arm"], checkpoint["micro"], checkpoint["ema"]) != ("P111", 256, "fixed_996"):
            continue
        step = checkpoint["step"]
        for point in checkpoint["points"]:
            if point["reused_formal"] or tuple(point[k] for k in ("n_total", "n_cross", "n_same")) != (750, 600, 150):
                raise ValueError("expected new complete full750 curve points")
            strength = point["strength"]
            series.setdefault(strength, {})
            if step in series[strength]:
                raise ValueError("duplicate checkpoint strength")
            series[strength][step] = point
    if set(series) != {0.85, 1.0}:
        raise ValueError("expected both frozen strengths")
    common = sorted(set.intersection(*(set(points) for points in series.values())))
    if not common:
        raise ValueError("no shared observed checkpoint steps")
    horizon = 3500
    best = {s: max(points[t][Q] for t in common) for s, points in series.items()}
    rows = []
    equal_strength_mean = {}
    for t in common:
        regrets = {str(s): best[s] - points[t][Q] for s, points in series.items()}
        equal_strength_mean[str(t)] = fsum(points[t][Q] for points in series.values()) / len(series)
        rows.append({"step": t, "saved_updates": horizon-t, "saved_fraction": 1-t/horizon,
                     "observed_max_q_regret": max(regrets.values()), "q_regret_by_strength": regrets})
    minimax = min(rows, key=lambda row: (row["observed_max_q_regret"], row["step"]))
    windows = []
    for strength, points in sorted(series.items()):
        for t in common:
            for span in (400, 800):
                if t+span in points:
                    delta = points[t+span][Q] - points[t][Q]
                    windows.append({"strength": strength, "start": t, "end": t+span,
                                    "delta_q": delta, "delta_q_per_100_updates": delta*100/span})
    maxima = {}
    for strength, points in sorted(series.items()):
        qt = max(points, key=lambda t: points[t][Q])
        tt = max(points, key=lambda t: points[t]["cross600_target_top1"])
        maxima[str(strength)] = {"max_q_step": qt, "max_q": points[qt][Q],
                                   "max_top1_step": tt, "max_top1": points[tt]["cross600_target_top1"]}
    return {"observed_steps": common, "missing_steps": sorted(set(range(100, horizon+1, 100))-set(common)),
            "maxima_by_strength": maxima, "retrospective_common_step_minimax": minimax,
            "equal_strength_mean_q": equal_strength_mean,
            "equal_strength_mean_q_best_observed_step": max(equal_strength_mean, key=equal_strength_mean.get),
            "regret_at_all_observed_common_steps": rows, "fixed_span_observed_windows": windows,
            "scope": "Observed-subset retrospective oracle only; missing future is not zero gain; no fitted or validated stopping rule."}


def signal_diagnostics(curve: dict, alignment: dict) -> dict:
    panel = sorted(alignment["panel_points"], key=lambda row: row["step"])
    dense = {c["step"]: c for c in curve["checkpoints"] if c["micro"] == 256}
    groups = {"all_five_descriptive": panel,
              "verified_common_weights_only": [r for r in panel if r["weight_sha256"] is not None]}
    result = {}
    for name, records in groups.items():
        steps = [r["step"] for r in records]
        for r in records:
            if r["weight_sha256"] is not None and r["weight_sha256"] != dense[r["step"]]["weight_sha256"]:
                raise ValueError("panel/curve checkpoint SHA mismatch")
        rms, panel_q = ([r[k] for r in records] for k in ("interaction_rms", "score"))
        formal_q = [next(p[Q] for p in dense[t]["points"] if p["strength"] == .85) for t in steps]
        result[name] = {"steps": steps, "rho_rms_step": spearman(rms, steps),
                        "rho_rms_panel_q": spearman(rms, panel_q),
            "rho_rms_formal_q": spearman(rms, formal_q),
            "rho_step_formal_q": spearman([float(t) for t in steps], formal_q),
                        "panel_q_descending_steps": sorted(steps, key=lambda t: panel_q[steps.index(t)], reverse=True),
                        "formal_q_descending_steps": sorted(steps, key=lambda t: formal_q[steps.index(t)], reverse=True)}
    result["scope"] = "Different draft/tau/guidance; rank equivalence to step is not independent predictive value and does not disprove every possible amplitude threshold."
    return result


def replay_gate(records: list[dict]) -> dict:
    if not records or any(b["epoch"] <= a["epoch"] for a, b in zip(records, records[1:])):
        raise ValueError("gate trace must have strictly increasing epochs")
    replay = []
    for previous, current in zip(records, records[1:]):
        delta = current["gate"] - previous["gate"]
        ratio = current["ratio"] / max(previous["ratio"], 1e-12)
        fired = current["epoch"] >= 3 and delta > 0 and ratio <= .65
        replay.append({"epoch": current["epoch"], "gate_delta": delta,
                       "shared_ratio_step": ratio, "replayed_fired": fired, "recorded_stop": current["stop"]})
    return {"trace_epochs": len(records),
            "replayed_first_epoch": next((r["epoch"] for r in replay if r["replayed_fired"]), None),
            "recorded_first_epoch": next((r["epoch"] for r in records if r["stop"]), None),
            "transitions": replay}


def historical_diagnostics(root: Path) -> tuple[dict, list[Path]]:
    directory = root / "docs/reproduction"
    canonical = directory / "internal_dynamics_early_stop.csv"
    with canonical.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    records = [{"epoch": int(r["epoch"]), "gate": float(r["gate_mean"]),
                "ratio": float(r["shared_ll_hf_grad_ratio"]), "stop": bool(int(r["stop_requested"]))} for r in raw]
    traces = {"canonical_seed42": replay_gate(records)}
    robustness_path = directory / "internal_dynamics_robustness.csv"
    with robustness_path.open(encoding="utf-8", newline="") as stream:
        selections = {row["setting"]: row for row in csv.DictReader(stream)}
    traces["canonical_seed42"]["selected_epoch"] = 4
    traces["canonical_seed42"]["selection_metrics"] = selections["canonical"]["rho_step"]
    sources = [canonical, robustness_path]
    for suffix in ("seed7", "seed123", "b2", "b8", "b8_relative"):
        path = directory / f"internal_dynamics_robustness_{suffix}.jsonl"
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        records = [{"epoch": int(r["epoch"]), "gate": r["internal_probe_gate_mean"],
                    "ratio": r["internal_probe_shared_ll_hf_grad_ratio"],
                    "stop": bool(r["internal_probe_stop_requested"])} for r in raw]
        traces[suffix] = replay_gate(records)
        selection_key = "probe_" + suffix if suffix in {"b2", "b8_relative"} else suffix
        selected = selections.get(selection_key)
        traces[suffix]["retrospective_selected_epoch"] = int(selected["selected_epoch"]) if selected else None
        traces[suffix]["selection_rho_step"] = float(selected["rho_step"]) if selected else None
        sources.append(path)
    for name in ("seed7", "seed123"):
        evaluation = directory / f"internal_dynamics_{name}_eval.json"
        sources.append(evaluation)
        traces[name]["selected_checkpoint_evaluation"] = json.loads(evaluation.read_text(encoding="utf-8"))[0]
    return {"rule": "epoch>=3 AND delta_gate>0 AND (shared_LL/HF_ratio)/(previous_ratio)<=0.65; min_steps not reconstructed",
            "reported_selections_are_retrospective": True,
            "traces": traces,
            "scope": "Replay of the stated rule, not proof that each trace used those runtime settings; no complete future quality curves or R6.1 architecture equivalence."}, sources


def analyze(root: Path) -> dict:
    data = root / "docs/performance/data"
    curve_path = data / "r6_1_p_checkpoint_curve_test750.json"
    alignment_path = data / "r6_1_early_stop_cpu_alignment.json"
    curve, alignment = [json.loads(p.read_text(encoding="utf-8")) for p in (curve_path, alignment_path)]
    history, sources = historical_diagnostics(root)
    sources += [curve_path, alignment_path, Path(__file__).resolve()]
    return {"schema_version": 1, "execution": "CPU statistics only; stdlib; no torch/model/SSH/GPU calls",
            "source_sha256": {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources},
            "curve": curve_diagnostics(curve), "panel_signal": signal_diagnostics(curve, alignment),
            "historical_gate": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "common_step_oracle": result["curve"]["retrospective_common_step_minimax"],
                      "gate_replay": {k: (v["replayed_first_epoch"], v["recorded_first_epoch"])
                                      for k, v in result["historical_gate"]["traces"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
