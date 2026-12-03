"""Render the R6.1 training snapshot as an independent Cross600 view."""
from __future__ import annotations

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.eval.pareto import frontier_indices


STYLES = {
    ("P", "fixed_996"): ("o", "-"), ("P", "ramp_998"): ("^", "--"),
    ("E", "fixed_994"): ("s", "-"), ("E", "fixed_996"): ("D", "--"),
}


def render(source: Path, output: Path) -> None:
    snapshot = json.loads(source.read_text(encoding="utf-8"))
    protocol = snapshot["protocol"]
    if (protocol["name"], protocol["decoder"], protocol["same_bypass"]) != ("test750", "S10", False):
        raise ValueError("R6.1 requires S10 test750 with Same150 inference")
    arms = {arm["arm"]: arm["core"] for arm in snapshot["arms"]}
    points = [p for p in snapshot["points"] if not p["wrong_target"]]
    controls = len(snapshot["points"]) - len(points)
    if not points or any((p["n_total"], p["n_cross"], p["n_same"]) != (750, 600, 150) for p in points):
        raise ValueError("R6.1 Pareto points must have complete test750 counts")
    groups = defaultdict(list)
    for i, p in enumerate(points):
        groups[p["arm"], p["ema"]].append(i)

    colors = {arm: plt.get_cmap("tab10")(i % 10) for i, arm in enumerate(arms)}
    front_color = "#111827"
    titles = {}
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "r6.1", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
        for panel, (ax, metric, label) in enumerate(zip(
            axes, ("cross600_dino_s", "cross600_target_top1"), ("DINO-S", "CSD Top-1"),
        )):
            coordinates = [(p["cross600_dino_c"], p[metric]) for p in points]
            front = frontier_indices(coordinates)
            ax.plot(*zip(*(coordinates[i] for i in front)), color=front_color, linestyle=":", lw=1.8, zorder=2.5)
            for (arm, ema), series in groups.items():
                series.sort(key=lambda i: points[i]["level"])
                marker, line = STYLES[arms[arm], ema]
                ax.plot(*zip(*(coordinates[i] for i in series)), color=colors[arm], ls=line, lw=1.2, alpha=0.85)
                for i in series:
                    p = points[i]
                    gid = f"r61-{panel}-{i}"
                    ax.plot(*coordinates[i], color=colors[arm], marker=marker, ms=5, zorder=3, gid=gid)
                    titles[gid] = escape(
                        f"{arm} / {ema} / step {p['step']} / {p['level_label']} | "
                        f"C {p['cross600_dino_c']:.5f} | S {p['cross600_dino_s']:.5f} | "
                        f"Top-1 {p['cross600_target_top1']:.2%} | LSE {p['cross600_composite_dino_lse']:.4f}"
                    )
            ax.set(xlabel="DINO-C", ylabel=label, title=f"{label} vs DINO-C")
            ax.grid(alpha=0.2)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        handles = [Line2D([], [], color=color, lw=1.6, label=arm) for arm, color in colors.items()]
        handles += [Line2D([], [], color=front_color, marker=marker, linestyle=line, label=f"{core} {ema}")
                    for (core, ema), (marker, line) in STYLES.items()]
        handles.append(Line2D([], [], color=front_color, ls=":", label="R6.1 Pareto frontier"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=5, frameon=False)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.27, wspace=0.21)
        fig.suptitle("R6.1 training snapshot — Cross600", y=0.97)
        output.mkdir(parents=True, exist_ok=True)
        stem = output / "r6_1_pareto"
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        fig.savefig(stem.with_suffix(".png"), dpi=220)
        plt.close(fig)

    svg = "<svg" + stem.with_suffix(".svg").read_text(encoding="utf-8").split("<svg", 1)[1]
    for gid, title in titles.items():
        tag = f'<g id="{gid}">'
        svg = svg.replace(tag, f"{tag}<title>{title}</title>", 1)
    stem.with_suffix(".html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>R6.1 training snapshot — Cross600</title>'
        '<style>body{margin:1rem auto;padding:0 1rem;max-width:75rem;font:1rem system-ui}'
        'svg{display:block;width:100%;height:auto}</style>'
        f"<p>{len(points)} correct-target points from {len(arms)} arms; {controls} wrong-target controls excluded. "
        f"The dotted lines are the R6.1-only non-dominated sets. Hover a marker for its metrics.</p>{svg}</html>",
        encoding="utf-8",
    )
    print(f"R6.1 Pareto: {len(points)} measured points, {controls} controls excluded → {output}")


def cli(repo: Path, figures: Path, argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=figures / "r6_1_training")
    args = parser.parse_args(argv)
    render(repo / "docs/performance/data/r6_1_matrix_snapshot.json", args.output_dir)
