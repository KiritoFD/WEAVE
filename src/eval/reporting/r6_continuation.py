"""Plot R6.1 E-factorial continuation points on an isolated Pareto view."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from src.eval.pareto import frontier_indices


ROOT = Path(__file__).resolve().parents[3]
COLORS = {"E111": "#475569", "E110": "#0284c7", "E101": "#e11d48", "E011": "#7c3aed",
          "E100": "#059669", "E010": "#d97706", "E001": "#a16207", "E000": "#0f766e",
          "E000_L0": "#be123c", "E2000": "#0891b2", "E4000": "#65a30d", "E000_4000": "#9333ea"}
MARKERS = {"E111": "o", "E110": "s", "E101": "^", "E011": "D", "E100": "P", "E010": "v",
           "E001": "X", "E000": "<", "E000_L0": ">", "E2000": "h", "E4000": "8", "E000_4000": "*"}
LINESTYLES = {"fixed_994": "-", "fixed_996": "--"}
LEVELS = (0.5, 0.75, 1.0)


def load_points(snapshot_path: Path, continuation_path: Path) -> list[dict]:
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
    if snapshot["protocol"]["name"] != "test750" or continuation["source"]["protocol"] != (
            "V35 test750; S10; Same150 bypass=false; native E-Core direct forward (no P sampling or denoising schedule)"):
        raise ValueError("R6.1 E continuation requires native-E S10 test750 protocol")

    comparable = [
        {"arm": point["arm"], "ema": point["ema"], "level": point["level"],
         "c": point["cross600_dino_c"], "s": point["cross600_dino_s"],
         "lse": point["cross600_composite_dino_lse"], "top1": point["cross600_target_top1"],
         "lpips": point["cross600_lpips"], "same_top1": point["same150_target_top1"],
         "sha256": point["eval_sha256"]}
        for point in snapshot["points"]
        if point["arm"] in {"E111", "E110"} and point["ema"] in LINESTYLES and not point["wrong_target"]
    ]
    continuation_arms = (set(continuation["summary"]["formal_recipe_comparable_arms"])
                         | set(continuation["summary"]["duration_schedule_arms"]))
    if not continuation_arms.issubset(COLORS):
        raise ValueError(f"E continuation arms have no plot style: {sorted(continuation_arms - set(COLORS))}")
    continuation_records = {arm["arm"]: arm["points"] for arm in continuation["arms"]}
    if set(continuation_records) != continuation_arms or any(len(points) != 8 for points in continuation_records.values()):
        raise ValueError("each continuation arm must contain all eight frozen EMA/strength evaluations")
    comparable.extend(
        {"arm": arm["arm"], "ema": point["ema"], "level": point["lambda"],
         "c": point["C"], "s": point["S"], "lse": point["LSE"], "top1": point["top1"],
         "lpips": point["lpips"], "same_top1": point["sameTop1"], "sha256": point["sha256"]}
        for arm in continuation["arms"] if arm["arm"] in continuation_arms
        for point in arm["points"] if point["ema"] in LINESTYLES and not point["wrong"]
    )
    expected = ((len(continuation["summary"]["formal_recipe_comparable_arms"])
                 + len(continuation["summary"]["duration_schedule_arms"])) * 6 + 12)
    visible_arms = {point["arm"] for point in comparable}
    if (len(comparable) != expected or expected != 72
            or visible_arms != continuation_arms | {"E111", "E110"}):
        raise ValueError(f"expected {expected} comparable points (72 including legacy E baselines); got {len(comparable)}")
    for point in comparable:
        if point["level"] not in LEVELS:
            raise ValueError(f"unexpected lambda in R6.1 E points: {point['level']}")
    return comparable


def render(snapshot_path: Path, continuation_path: Path, output: Path) -> None:
    points = load_points(snapshot_path, continuation_path)
    continuation = json.loads(continuation_path.read_text(encoding="utf-8"))
    continuation_arms = (set(continuation["summary"]["formal_recipe_comparable_arms"])
                         | set(continuation["summary"]["duration_schedule_arms"]))
    comparable_fronts = [
        frontier_indices([(point["c"], point[metric]) for point in points])
        for metric in ("s", "top1")
    ]
    titles: dict[str, str] = {}
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "r6.1-continuation-20261203", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
        for panel, (ax, metric, label, ylim) in enumerate(zip(
                axes, ("s", "top1"), ("DINO-S", "CSD Top-1"), ((0.37, 0.53), (0.0, 0.85)))):
            coordinates = [(point["c"], point[metric]) for point in points]
            front = comparable_fronts[panel]
            x_values, y_values = zip(*coordinates)
            x_padding = max(0.01, (max(x_values) - min(x_values)) * 0.04)
            if metric == "top1":
                ylim = (0.0, min(1.0, max(y_values) + 0.04))
            else:
                y_padding = max(0.01, (max(y_values) - min(y_values)) * 0.06)
                ylim = (max(0.0, min(y_values) - y_padding), min(1.0, max(y_values) + y_padding))
            ax.plot(*zip(*(coordinates[index] for index in front)), color="#111827", linestyle=":", lw=2.0,
                    zorder=2.5)
            for arm in COLORS:
                for ema in LINESTYLES:
                    series = sorted((point for point in points if point["arm"] == arm and point["ema"] == ema),
                                    key=lambda point: point["level"])
                    coords = [(point["c"], point[metric]) for point in series]
                    ax.plot(*zip(*coords), color=COLORS[arm], ls=LINESTYLES[ema], lw=1.2, alpha=0.75)
                    for point in series:
                        gid = f"r61e-{panel}-{point['arm']}-{point['ema']}-{point['level']:.2f}"
                        ax.scatter(point["c"], point[metric], color=COLORS[arm], marker=MARKERS[arm], s=34,
                                   zorder=3, gid=gid)
                        titles[gid] = escape(
                            f"{point['arm']} / {point['ema']} / λ={point['level']:.2f} | "
                            f"C={point['c']:.5f} | S={point['s']:.5f} | "
                            f"LSE={point['lse']:.5f} | Top-1={point['top1']:.2%} | "
                            f"LPIPS={point['lpips']:.5f} | Same150 Top-1={point['same_top1']:.2%} | "
                            f"eval SHA256={point['sha256']}"
                        )
            ax.set(xlabel="DINO-C ↑", ylabel=f"{label} ↑",
                   xlim=(min(x_values) - x_padding, max(x_values) + x_padding), ylim=ylim,
                   title=f"DINO-C vs {label}")
            ax.grid(alpha=0.2)
        axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        arm_order = ("E111", "E110", *sorted(continuation_arms))
        handles = [Line2D([], [], color=COLORS[arm], marker=MARKERS[arm], label=arm)
                   for arm in arm_order]
        handles += [Line2D([], [], color="#334155", linestyle=style, label=ema) for ema, style in LINESTYLES.items()]
        handles.append(Line2D([], [], color="#111827", linestyle=":", label="Comparable R6.1 E Pareto front"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.24, wspace=0.24)
        fig.suptitle("R6.1 E-factorial continuation — Cross600 / fixed EMA", y=0.97)
        output.mkdir(parents=True, exist_ok=True)
        stem = output / "r6_1_e_continuation_20261203"
        fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
        fig.savefig(stem.with_suffix(".png"), dpi=220)
        plt.close(fig)

    svg_path = stem.with_suffix(".svg")
    svg = "<svg" + svg_path.read_text(encoding="utf-8").split("<svg", 1)[1]
    for gid, title in titles.items():
        tag = f'<g id="{gid}">'
        svg = svg.replace(tag, f"{tag}<title>{title}</title>", 1)
    caption = (
        f"{len(points)} protocol-comparable correct-target points: E111/E110 legacy baselines and "
        f"{len(continuation_arms)} native E arms from the Dec 3 continuation, comprising matched recipe ablations "
        "plus duration/schedule comparisons; each arm has fixed_994/fixed_996 at λ=0.50/0.75/1.00. "
        "The evaluator is one direct E forward per batch, not the P sampling schedule. "
        "GAN-off arms do not construct or load a discriminator; E010's differing CNX request "
        "flag is therefore inert. The dotted envelopes use all protocol-comparable points. Wrong-target controls are "
        "excluded. Hover markers for Cross600 DINO-C/S, negative-log composite, Top-1, LPIPS, Same150 Top-1, "
        "and source eval SHA256."
    )
    stem.with_suffix(".html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>R6.1 E-factorial continuation Pareto</title>'
        '<style>body{margin:1rem auto;padding:0 1rem;max-width:78rem;font:1rem system-ui}'
        'svg{display:block;width:100%;height:auto}</style>'
        f"<p>{escape(caption)}</p>{svg}</html>", encoding="utf-8")
    print(f"Wrote {len(points)} comparable points from {len(continuation_arms) + 2} E arms; "
          f"excluded {continuation['summary']['omitted_wrong_target_control_points']} wrong-target controls: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ROOT / "docs/performance/data/r6_1_matrix_snapshot.json")
    parser.add_argument("--continuation", type=Path,
                        default=ROOT / "docs/performance/data/r6_1_e_continuation_20261203.json")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "docs/performance/figures/r6_1_training/continuation_20261203")
    args = parser.parse_args()
    render(args.snapshot, args.continuation, args.output_dir)


if __name__ == "__main__":
    main()
