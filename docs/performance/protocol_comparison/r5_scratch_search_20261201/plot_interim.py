"""Render only verified interim R5 P/E scratch points; no new evaluation is implied."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "r5_interim_points.json").read_text(encoding="utf-8"))
COLORS = {"P00": "#64748b", "P04": "#059669", "P05": "#dc2626",
          "E00": "#64748b", "E01": "#2563eb", "E02": "#d97706", "E03": "#9333ea"}
MARKERS = {"P00": "o", "P04": "s", "P05": "^", "E00": "o", "E01": "s", "E02": "^", "E03": "D"}
LABELS = {"P00": "P00 AdamW 3e-4", "P04": "P04 AdamW 1.5e-4", "P05": "P05 AdamW 4.5e-4",
          "E00": "E00 G LR 4.5e-4", "E01": "E01 G LR 3e-4", "E02": "E02 G LR 6e-4",
          "E03": "E03 G beta1 .9"}

fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), dpi=180, constrained_layout=True)
def nondominated(rows, ykey, *, y_lower_is_better=False):
    front = []
    for point in rows:
        dominated = any(
            other is not point
            and other["dino_c"] >= point["dino_c"]
            and ((other[ykey] <= point[ykey]) if y_lower_is_better else (other[ykey] >= point[ykey]))
            and (other["dino_c"] > point["dino_c"]
                 or (other[ykey] < point[ykey] if y_lower_is_better else other[ykey] > point[ykey]))
            for other in rows
        )
        if not dominated:
            front.append(point)
    return sorted(front, key=lambda point: point["dino_c"])


for ax, ykey, ylabel, y_lower_is_better in [
    (axes[0], "dino_s", "DINO-S ↑", False),
    (axes[1], "target_top1", "CSD Target Top-1 (%) ↑", False),
    (axes[2], "lpips", "LPIPS (source difference; lower = less change) ↓", True),
]:
    for arm in LABELS:
        rows = sorted((row for row in DATA if row["arm"] == arm), key=lambda row: float(row["level"][1:]))
        if not rows:
            continue
        xs = [row["dino_c"] for row in rows]
        ys = [row[ykey] for row in rows]
        ax.plot(xs, ys, color=COLORS[arm], lw=1.0, alpha=.34)
        ax.scatter(xs, ys, color=COLORS[arm], marker=MARKERS[arm], s=36,
                   edgecolors="white", linewidths=.45, label=LABELS[arm], zorder=3)
        for row in rows:
            level = float(row["level"][1:]) / 100.0
            knob = "s" if row["core"] == "P" else "λ"
            ax.annotate(f"{knob}={level:.2f}", (row["dino_c"], row[ykey]), xytext=(3, 3),
                        textcoords="offset points", fontsize=6.2, color=COLORS[arm])
    frontier = nondominated(DATA, ykey, y_lower_is_better=y_lower_is_better)
    if len(frontier) > 1:
        ax.plot([point["dino_c"] for point in frontier], [point[ykey] for point in frontier],
                color="#111827", lw=1.7, linestyle=(0, (2, 2)), marker="D", markersize=3.4,
                label="Combined observed frontier", zorder=4)
    ax.set_xlabel("DINO-C (content preservation) ↑")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=.28)
    ax.legend(fontsize=6.2, frameon=False, loc="best")
axes[0].set_title("Interim Pareto: Content vs Style")
axes[1].set_title("Interim Pareto: Content vs Style Classification")
axes[2].set_title("Interim Content-Change Tradeoff")
fig.suptitle("R5 seed42 scratch interim — Cross600 / fixed_996; not a final selection", fontsize=11)
fig.savefig(ROOT / "r5_interim_pareto.svg", bbox_inches="tight")
plt.close(fig)
print(ROOT / "r5_interim_pareto.svg")
