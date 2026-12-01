"""Render an R4-only Pareto study from verified test750 rows."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evidence import canonical_tasks, load_rows
from .report import _evaluation_file
from .status import DEFAULT_RUN


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = ROOT / "runs/r4_recipe_tuning_20261130/source_evidence/r4_1_evidence"
DEFAULT_OUTPUT = ROOT / "docs/performance/protocol_comparison/r4_recipe_tuning_20261130/figures"


def _records(bundle: Path) -> list[dict]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    canonical = canonical_tasks()
    result = []
    for item in manifest["evaluations"]:
        parts = item["bundle_path"].split("/")
        family, label = parts[1:3]
        if family == "continuation_weights":
            source_arm, weight = label.split("__", 1)[1].rsplit("__", 1)
            name, arm = f"{source_arm} [{weight}]", source_arm
            level = parts[3]
        else:
            name, arm, level = label, label, parts[3]
        source = bundle / item["bundle_path"]
        rows = load_rows(source, canonical, require_quality=True)
        scope = [row for row in rows if row["is_cross"]]
        record = {
            "name": name, "arm": arm, "level": level, "family": family,
            "dc": float(np.mean([row["dino_c"] for row in scope])),
            "ds": float(np.mean([row["dino_s"] for row in scope])),
            "t1": 100 * float(np.mean([row.get("target_top1", row.get("top1")) for row in scope])),
            "lpips": float(np.mean([row["lpips"] for row in scope])),
            "same_top1": 100 * float(np.mean([row.get("target_top1", row.get("top1")) for row in rows if not row["is_cross"]])),
        }
        result.append(record)
    return result


def nondominated(points: list[dict], metric: str) -> list[dict]:
    return [point for point in points if not any(
        other["dc"] >= point["dc"] and other[metric] >= point[metric]
        and (other["dc"] > point["dc"] or other[metric] > point[metric])
        for other in points if other is not point)]


def draw(bundle: Path = DEFAULT_BUNDLE, output: Path = DEFAULT_OUTPUT) -> list[dict]:
    points = _records(bundle)
    base_p = sorted([p for p in points if p["arm"] == "R0-P-original"], key=lambda p: p["dc"])
    base_e = sorted([p for p in points if p["arm"] == "R0-E-original"], key=lambda p: p["dc"])
    if len(base_p) != 3 or len(base_e) != 3:
        raise ValueError("R0 original baselines must retain all three measured levels")
    candidate = [p for p in points if p["arm"].startswith(("R2-", "R3-", "R4-", "R5-", "R6-"))]
    if not candidate:
        raise ValueError("No completed candidate rows")
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    base_color = "#167c5a"
    candidate_color = "#81419b"
    for arm, color in (("R0-P-original", "#cc5544"), ("R0-E-original", base_color)):
        selected = sorted([p for p in points if p["arm"] == arm], key=lambda p: p["dc"], reverse=True)
        axes[0].plot([p["dc"] for p in selected], [p["ds"] for p in selected], "o-", color=color, alpha=.85, label=arm)
        axes[1].plot([p["dc"] for p in selected], [p["t1"] for p in selected], "o-", color=color, alpha=.85, label=arm)
    axes[0].scatter([p["dc"] for p in candidate], [p["ds"] for p in candidate], s=20, alpha=.22, color=candidate_color, label="all completed variants")
    axes[1].scatter([p["dc"] for p in candidate], [p["t1"] for p in candidate], s=20, alpha=.22, color=candidate_color, label="all completed variants")
    pareto_s = nondominated(candidate + base_p + base_e, "ds")
    pareto_t = nondominated(candidate + base_p + base_e, "t1")
    for ax, metric, selected, ylabel in ((axes[0], "ds", pareto_s, "DINO-S"), (axes[1], "t1", pareto_t, "CSD Top-1 (%)")):
        curve = sorted(selected, key=lambda p: p["dc"], reverse=True)
        ax.plot([p["dc"] for p in curve], [p[metric] for p in curve], "--", color="#27344a", linewidth=1.2, label="measured nondominated envelope")
        ax.set_xlabel("DINO-C (Cross600)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("R4.1 measured test750 points and the original checkpoints")
    fig.text(.5, -.015, "Cross600; original E/P and 339 validated task-level evaluations. Each point is a real evaluated setting; dashed envelope is not an interpolated or smoothed curve. Candidate selection used this same test set.", ha="center", fontsize=8)
    for ext in ("png", "svg"):
        fig.savefig(output / f"r4_cross600_pareto.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    payload = {"scope": "Cross600", "rows": points,
               "frontier_dino_c_dino_s": pareto_s,
               "frontier_dino_c_top1": pareto_t,
               "warning": "All candidate selection used the same test750; this plot is exploratory and is not independent validation. No interpolation or smoothing is used."}
    (output / "r4_cross600_pareto.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return points


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    points = draw(args.bundle, args.output)
    print(f"Rendered {len(points)} verified points into {args.output}")


if __name__ == "__main__":
    main()
