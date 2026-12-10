"""Paper-page-1 style comparison of new P2A/R5 frontiers vs matched baselines.

Reads the frozen same-board referee summaries and source-cluster paired bootstrap. It
plots DINO-C vs DINO-S and DINO-C vs CSD target-centre argmax for each dataset. No speed
panel is shown because baseline timing protocols are not matched.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs/ablation/adapt_baseline_evidence_20261210/baseline_metrics.json"
OURS = ROOT / "runs/adaptation_20261209"
PAIRED = ROOT / "docs/ablation/adapt_baseline_evidence_20261210/paired_source_bootstrap_10k.json"
OUT = ROOT / "docs/ablation/figures"

COLORS = {"baseline": "#b94708", "E": "#0d9488", "P": "#2563eb", "released": "#64748b"}
LABELS = {
    "identity": "Identity", "adain": "AdaIN", "wct": "WCT", "samst": "SaMST",
    "samam": "SaMAM", "sdturbo": "SD-Turbo", "styleid": "StyleID",
    "stytr2": "StyTr$^2$", "aespa": "AesPA", "weave": "Released WEAVE",
}


def get_point(summary: dict) -> tuple[float, float, float]:
    means = summary["cross600"]["means"]
    return means["dino_c"], means["dino_s"], 100.0 * means["target_top1"]


def annotate(ax, x, y, label, offset):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=7.3,
                color="#172033", annotation_clip=True)


def dataset_panel(ax_style, ax_top, dataset, title, baseline_names, pair_note):
    baseline = json.loads(BASE.read_text(encoding="utf-8"))[dataset]
    ours = json.loads((OURS / f"{dataset}_metrics.json").read_text(encoding="utf-8"))["summary"]

    offsets = {
        "p2a": {
            "style": {"identity": (-40, 10), "adain": (-24, -16), "wct": (-18, 9), "samst": (-46, 9),
                      "samam": (8, -16), "sdturbo": (8, -9), "styleid": (-14, -13),
                      "stytr2": (-38, 8), "aespa": (8, -15), "weave": (11, 9)},
            "top": {"identity": (-34, 12), "adain": (-30, -14), "wct": (8, 8), "samst": (-44, -2),
                    "samam": (6, -16), "sdturbo": (-40, 8), "styleid": (-32, -14),
                    "stytr2": (-39, 8), "aespa": (-38, -16), "weave": (11, -16)},
        },
        "r5": {
            "style": {"aespa": (9, -17), "stytr2": (8, -8)},
            "top": {"aespa": (9, -17), "stytr2": (9, 8)},
        },
    }[dataset]
    arm_offsets = {
        ("p2a", "top", "P_s085"): (7, 8),
        ("p2a", "top", "P_s100"): (12, 2),
        ("p2a", "top", "P_s125"): (8, 8),
        ("p2a", "top", "P_s150"): (8, 8),
        ("p2a", "top", "E_l100"): (-42, -18),
        ("p2a", "top", "E_l075"): (8, -17),
        ("p2a", "style", "P_s060"): (8, -15),
        ("p2a", "style", "E_l050"): (7, -14),
        ("r5", "top", "P_s100"): (-45, -26),
        ("r5", "top", "E_l100"): (9, 12),
        ("r5", "top", "P_s085"): (-42, -14),
        ("r5", "style", "P_s150"): (-40, 11),
        ("r5", "style", "P_s125"): (9, 10),
        ("r5", "style", "P_s100"): (-36, 8),
        ("r5", "style", "P_s085"): (7, 8),
    }

    # Historical baselines. Released WEAVE is a separate reference point, not a new-model arm.
    for method in baseline_names:
        x, ys, yt = get_point(baseline[method])
        released = method == "weave"
        color = COLORS["released"] if released else COLORS["baseline"]
        marker = "D" if released else "s"
        size = 48 if released else 38
        ax_style.scatter(x, ys, c=color, marker=marker, s=size, zorder=4)
        ax_top.scatter(x, yt, c=color, marker=marker, s=size, zorder=4)
        show_baseline_label = dataset == "p2a" or method in {"stytr2", "aespa"}
        if show_baseline_label:
            label = "Released" if method == "weave" else LABELS[method]
            style_offset = offsets["style"][method]
            top_offset = offsets["top"][method]
            annotate(ax_style, x, ys, label, style_offset)
            annotate(ax_top, x, yt, label, top_offset)

    # The adapted E and P quality-control curves.
    for branch, knobs, color, marker, prefix in (
        ("E", ("E_l050", "E_l075", "E_l090", "E_l100"), COLORS["E"], "^", "E"),
        ("P", ("P_s060", "P_s085", "P_s100", "P_s125", "P_s150"), COLORS["P"], "o", "P"),
    ):
        pts = [(get_point(ours[k]), k) for k in knobs]
        pts.sort(key=lambda item: item[0][0], reverse=True)
        ax_style.plot([p[0][0] for p in pts], [p[0][1] for p in pts], color=color,
                      lw=1.45, alpha=.76, zorder=2)
        ax_top.plot([p[0][0] for p in pts], [p[0][2] for p in pts], color=color,
                    lw=1.45, alpha=.76, zorder=2)
        for (x, ys, yt), key in (item for item in pts):
            ax_style.scatter(x, ys, c=color, marker=marker, s=43, edgecolors="white",
                             linewidths=.55, zorder=5)
            ax_top.scatter(x, yt, c=color, marker=marker, s=43, edgecolors="white",
                           linewidths=.55, zorder=5)
            knob = key.split("_")[-1]
            value = int(knob[1:]) / 100.0
            suffix = f"λ={value:.2f}" if prefix == "E" else f"s={value:.2f}"
            label = f"{prefix} {suffix}"
            show_label = prefix == "P" and key in {"P_s085", "P_s100", "P_s125", "P_s150"}
            if show_label:
                style_off = arm_offsets.get((dataset, "style", key), (4, 5))
                top_off = arm_offsets.get((dataset, "top", key), (4, 5 if yt % 2 else -12))
                annotate(ax_style, x, ys, label, style_off)
                annotate(ax_top, x, yt, label, top_off)

    ax_style.set_title(f"{title}: content vs. style", fontsize=10, pad=8)
    ax_style.set_xlabel("DINO-C (content) ↑")
    ax_style.set_ylabel("DINO-S (style similarity) ↑")
    ax_top.set_title(f"{title}: content vs. target-class hit", fontsize=10, pad=8)
    ax_top.set_xlabel("DINO-C (content) ↑")
    ax_top.set_ylabel("CSD target-centre argmax (%) ↑")
    for ax in (ax_style, ax_top):
        ax.grid(True, color="#d9dee7", lw=.55, alpha=.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0.08, 1.02)
    ax_top.axhline(20, color="#be123c", ls=(0, (4, 3)), lw=.9, alpha=.75)
    ax_top.text(.985, 20.8, "5-way chance", color="#9f1239", fontsize=7,
                ha="right", va="bottom")
    ax_top.text(.025, .96, pair_note, transform=ax_top.transAxes, ha="left", va="top",
                fontsize=7.2, color="#172033",
                bbox={"boxstyle": "round,pad=.35", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": .93})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.1), constrained_layout=True)
    dataset_panel(
        axes[0, 0], axes[0, 1], "p2a", "P2A-256",
        ("identity", "adain", "wct", "samst", "samam", "sdturbo", "styleid", "stytr2", "aespa", "weave"),
        "At s=1.00 vs StyTr²:\n+14.0 pp Top-1 [9.67, 18.33]\n+0.0395 DINO-C; LPIPS −0.1040",
    )
    dataset_panel(
        axes[1, 0], axes[1, 1], "r5", "R5-WikiArt",
        ("aespa", "stytr2"),
        "At s=1.00:\nvs AesPA +0.50 pp [−3.83, 4.83]\nvs StyTr² −3.83 pp [−8.00, 0.33]",
    )

    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], color=COLORS["baseline"], marker="s", ls="None", ms=6, label="Matched historical baselines"),
        Line2D([], [], color=COLORS["released"], marker="D", ls="None", ms=6, label="Released WEAVE reference"),
        Line2D([], [], color=COLORS["E"], marker="^", lw=1.3, ms=6, label="New E-Core adaptation"),
        Line2D([], [], color=COLORS["P"], marker="o", lw=1.3, ms=6, label="New P-Core adaptation"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(.5, -.018), fontsize=8.3)
    fig.suptitle("Adapted CLEAVE on P2A-256 and R5-WikiArt", fontsize=14, fontweight="bold", y=1.015)
    fig.text(.5, -.045,
             "Cross600 only; each blue/teal point is a measured strength. Higher is better on all axes. "
             "P2A baseline images were generated at 256px then resized to 512px for scoring. "
             "R5 has only two matched baselines. Error bars omitted; paired source-bootstrap CIs are annotated at s=1.00.",
             ha="center", va="top", fontsize=7.5, color="#475569")
    for ext in ("svg", "png", "pdf"):
        fig.savefig(OUT / f"adapt_p2a_r5_pareto_20261210.{ext}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    svg_path = OUT / "adapt_p2a_r5_pareto_20261210.svg"
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
                        encoding="utf-8")
    png = base64.b64encode((OUT / "adapt_p2a_r5_pareto_20261210.png").read_bytes()).decode("ascii")
    html = (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>P2A/R5 Pareto comparison</title>"
        "<style>body{font:15px/1.5 system-ui,sans-serif;color:#172033;margin:18px;max-width:1400px}"
        "h1{font-size:21px;margin:0 0 8px}p{color:#475569;margin:8px 0 14px}img{width:100%;height:auto}</style>"
        "<h1>P2A-256 与 R5-WikiArt：适配 CLEAVE vs. 同任务 Baseline</h1>"
        "<p>复刻论文首页两个质量前沿：DINO-C vs. DINO-S，以及 DINO-C vs. CSD target-centre argmax。"
        "Cross600；横轴越右内容保持越好。P2A 历史图原生 256px，评分时缩放至 512px；"
        "R5 当前只有两个标签匹配 baseline。argmax 无 margin 门槛，不等同于人工视觉成功。</p>"
        f"<img src='data:image/png;base64,{png}' alt='P2A/R5 quality Pareto comparison'>"
        "<p><b>结论：</b>P2A 的 P_s1.00 相对 StyTr² 提升 Top-1 +14.0pp "
        "(95% CI [9.67,18.33])，DINO-C 高 .0395、LPIPS 低 .1040；当前同 board 证据支持该工作点占优。"
        "R5 的 P_s1.00 对 AesPA/StyTr² 的 Top-1 差均不显著；s=1.25 分类更高但以内容保持为代价。"
        "两数据集不能合并宣称全面占优。</p></html>"
    )
    (OUT / "adapt_p2a_r5_pareto_20261210.html").write_text(html, encoding="utf-8")
    print(OUT / "adapt_p2a_r5_pareto_20261210.svg")


if __name__ == "__main__":
    main()
