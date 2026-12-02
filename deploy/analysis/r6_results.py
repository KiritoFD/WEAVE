"""Render the completed R6 latent factorial and fixed-checkpoint solver sweep."""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/performance/r6_latent"
FIGURES = ROOT / "docs/performance/figures"
ARMS = ("L00", "L10", "L01", "L11")
STRENGTHS = (0.5, 0.75, 1.0)
COLORS = {"L00": "#2563eb", "L10": "#0891b2", "L01": "#d97706", "L11": "#be123c"}
MARKERS = {0.5: "o", 0.75: "s", 1.0: "^"}


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def mean_cells(factorial: dict) -> dict:
    cells = factorial["cells"]
    out = {}
    for arm in ARMS:
        for strength in STRENGTHS:
            key = f"{strength:.2f}"
            tracks = [cells[f"{arm}|{ema}|{key}"] for ema in factorial["ema_tracks"]]
            out[arm, strength] = {
                split: {
                    metric: sum(track[split][metric] for track in tracks) / len(tracks)
                    for metric in ("dino_c", "dino_s", "target_top1", "lpips")
                }
                for split in ("cross600", "same150")
            }
    return out


def frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return sorted(
        (x, y) for x, y in points
        if not any(xx >= x and yy >= y and (xx > x or yy > y) for xx, yy in points)
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(DATA / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(DATA / f"{stem}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    svg_path = DATA / f"{stem}.svg"
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    title = "R6 latent factorial Pareto" if stem == "pareto" else "R6 solver quality gate and latency"
    (DATA / f"{stem}.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        f"<title>{title}</title>"
        '<style>body{font:16px system-ui;color:#172033;max-width:1450px;margin:24px auto;padding:0 18px}'
        'img{width:100%;height:auto}p{line-height:1.55}</style>'
        f"<h1>{title}</h1><img src=\"{stem}.svg\" alt=\"{title}\">"
        '<p>R6 measured Test750: Cross600 coordinates, Same150 separate; paired intervals use 150 source clusters. '
        'Two EMA tracks share one training initialization. See the linked report for absolute scores and limits.</p></html>',
        encoding="utf-8",
    )


def draw_pareto(cells: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    for ax, (metric, label, scale) in zip(
        axes,
        (("dino_s", "DINO-S ↑", 1), ("target_top1", "CSD Top-1 (%) ↑", 100)),
    ):
        points = [
            (cells[arm, strength]["cross600"]["dino_c"],
             cells[arm, strength]["cross600"][metric] * scale)
            for arm in ARMS for strength in STRENGTHS
        ]
        curve = frontier(points)
        ax.plot(*zip(*curve), color="#334155", ls="--", lw=1.3, alpha=0.7, label="R6 observed frontier")
        for arm in ARMS:
            series = [
                (cells[arm, strength]["cross600"]["dino_c"],
                 cells[arm, strength]["cross600"][metric] * scale)
                for strength in STRENGTHS
            ]
            ax.plot(*zip(*series), color=COLORS[arm], alpha=0.45, lw=1.2)
            for strength, (x, y) in zip(STRENGTHS, series):
                ax.scatter(x, y, color=COLORS[arm], marker=MARKERS[strength], s=67,
                           edgecolor="white", linewidth=0.8, zorder=3)
        ax.set(xlabel="DINO-C ↑", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0].set_title("Content × target-style similarity")
    axes[1].set_title("Content × target classification")
    arm_legend = [Line2D([], [], color=COLORS[arm], marker="o", label=arm) for arm in ARMS]
    strength_legend = [
        Line2D([], [], color="#475569", marker=MARKERS[x], ls="none", label=f"λ={x:.2f}")
        for x in STRENGTHS
    ]
    fig.legend(handles=arm_legend + strength_legend, loc="lower center", ncol=7,
               bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.suptitle("R6 pure-latent E-Core: 12 observed Cross600 points", fontweight="bold")
    fig.text(0.5, -0.08, "Each point averages two EMA tracks from one shared training initialization; lines join measured λ only.",
             ha="center", fontsize=9, color="#475569")
    save_figure(fig, "pareto")


def draw_inference(paired: dict, five: dict, timing: dict) -> None:
    strengths = [float(s) for s in paired["strengths"]]
    four = [paired["strengths"][str(s)] for s in strengths]
    six_ms = [timing["six_step_b4_p50_ms"][str(s)] for s in strengths]
    four_ms = [row["timing"]["b4"]["wall_p50_ms_img"] for row in four]
    fig, (ax, gate) = plt.subplots(2, 1, figsize=(10.5, 7), sharex=True,
                                    gridspec_kw={"height_ratios": [1.2, 1]}, constrained_layout=True)
    ax.plot(strengths, six_ms, "o-", color="#475569", label="6 steps: reference")
    ax.plot(strengths, four_ms, "o-", color="#2563eb", label="4 steps")
    ax.scatter([1.25], [timing["five_step_b4_p50_ms_at_1_25"]], marker="D",
               color="#16a34a", s=90, zorder=5, label="5 steps: 1.25 rescue")
    ax.set(ylabel="B4 wall P50 (ms/image) ↓", title="RTX 3060 fixed V35 checkpoint · CPU RGB → CPU RGB")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=3)
    means = [row["same150"]["target_top1"]["delta"] for row in four]
    lows = [row["same150"]["target_top1"]["ci95"][0] for row in four]
    highs = [row["same150"]["target_top1"]["ci95"][1] for row in four]
    gate.errorbar(strengths, means, yerr=[[m-lo for m, lo in zip(means, lows)],
                                         [hi-m for m, hi in zip(means, highs)]],
                  fmt="o", color="#2563eb", capsize=4, label="4 − 6 steps")
    rescue = five["same150"]["target_top1"]
    gate.errorbar([1.25], [rescue["delta"]],
                  yerr=[[rescue["delta"] - rescue["ci95"][0]],
                        [rescue["ci95"][1] - rescue["delta"]]],
                  fmt="D", color="#16a34a", capsize=5, label="5 − 6 steps at 1.25")
    gate.axhline(-2, color="#dc2626", ls="--", lw=1, label="Predeclared lower limit −2 pp")
    gate.set(xlabel="P strength", ylabel="Same150 Top-1 Δ (pp) ↑", xticks=strengths)
    gate.grid(alpha=0.2)
    gate.legend(frameon=False, ncol=3)
    fig.suptitle("R6 solver sweep: 4 steps pass at five strengths; 5 steps rescue 1.25", fontweight="bold")
    save_figure(fig, "inference")


def append_canonical() -> None:
    html_path = FIGURES / "cleave_pareto_latest.html"
    svg_path = FIGURES / "cleave_pareto_latest.svg"
    page = html_path.read_text(encoding="utf-8")
    section = (
        '<section id="r6-latent-results" style="padding:24px;background:#fff;color:#172033">'
        '<h2>R6 · Pure-latent 2×2 factorial</h2>'
        '<p>12 observed Cross600 points (4 arms × 3 strengths), each averaging two EMA tracks from one initialization. '
        'Same150 and paired uncertainty are reported separately.</p>'
        '<iframe src="../r6_latent/pareto.html" title="R6 latent Pareto" '
        'style="width:100%;height:640px;border:0"></iframe>'
        '<p><a href="../r6_latent/inference.html">Solver latency and Same150 gate</a> · '
        '<a href="../../system/optimization/3060_R6_LATENT_RESULTS.md">Full report</a></p></section>'
    )
    page = re.sub(r'\s*<section id="r6-latent-results".*?</section>\s*(?=</body>)',
                  "", page, flags=re.S)
    page = page.replace("</body>", section + "\n</body>", 1)
    html_path.write_text(page, encoding="utf-8")

    vector = svg_path.read_text(encoding="utf-8")
    marker = re.search(r'<!-- R6_LATENT_BEGIN old_height=([\d.]+) -->.*?<!-- R6_LATENT_END -->',
                       vector, flags=re.S)
    if marker:
        vector = vector[:marker.start()] + vector[marker.end():]
        old_height = float(marker[1])
    else:
        old_height = float(re.search(r'viewBox="0 0 [\d.]+ ([\d.]+)"', vector)[1])
    width = float(re.search(r'viewBox="0 0 ([\d.]+) [\d.]+"', vector)[1])
    panel_height = 560 * width / 1000
    vector = re.sub(r'viewBox="0 0 [\d.]+ [\d.]+"',
                    f'viewBox="0 0 {width:g} {old_height + panel_height:g}"', vector, count=1)
    vector = re.sub(r'height="[\d.]+pt"',
                    f'height="{old_height + panel_height:g}pt"', vector, count=1)
    encoded = base64.b64encode((DATA / "pareto.svg").read_bytes()).decode("ascii")
    panel = (
        f'<!-- R6_LATENT_BEGIN old_height={old_height:g} -->'
        f'<g id="r6-latent-panel" transform="translate(0 {old_height:g}) scale({width / 1000:g})">'
        '<rect width="1000" height="560" fill="white"/>'
        f'<image width="1000" height="560" xlink:href="data:image/svg+xml;base64,{encoded}"/>'
        '</g><!-- R6_LATENT_END -->'
    )
    vector = vector.replace("</svg>", panel + "</svg>", 1)
    svg_path.write_text(vector, encoding="utf-8")


def main() -> None:
    factorial = load("factorial_contrasts.json")
    paired = load("paired_inference_results.json")
    five = load("five_step_fallback.json")
    timing = load("inference_timing.json")
    draw_pareto(mean_cells(factorial))
    draw_inference(paired, five, timing)
    append_canonical()


def cli(original_main, repo, fig_dir) -> None:
    if sys.argv[1:] == ["--r6-latent"]:
        main()
        return
    from docs.performance.plot_simplification_extension import cli as previous_cli
    previous_cli(original_main, repo, fig_dir)


if __name__ == "__main__":
    main()
