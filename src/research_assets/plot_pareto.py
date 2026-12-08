"""Render an evidence-bound CLEAVE Pareto triptych from the saved comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/performance/protocol_comparison/comparison.json"
OUT = ROOT / "docs/presentation/figures"
INK = "#142B3C"
TEAL = "#059669"
E_COLOR = "#0D9488"
BLUE = "#3F77AA"
PURPLE = "#753BB7"
AMBER = "#BD6F19"
RED = "#C73E59"
GREY = "#718096"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def quality(row: dict, scope: str) -> dict:
    metrics = row["scopes"][scope]
    c, s, top1 = metrics["dc"], metrics["ds"], metrics["t1"] / 100
    return {
        "name": row["name"],
        "branch": row.get("branch"),
        "knob": row.get("knob"),
        "n": metrics["n"],
        "dino_c": c,
        "dino_s": s,
        "target_top1_percent": metrics["t1"],
        "q_negative_logsumexp": -np.log(np.exp(-10 * c) + np.exp(-15 * s)),
        "balanced_log_composite": np.log(c) + 0.5 * (np.log(s) + np.log(top1)),
        "throughput_img_s": row.get("ips"),
    }


def frontier(rows: list[dict], x_key: str, y_key: str) -> list[dict]:
    return [
        point for i, point in enumerate(rows)
        if not any(
            i != j
            and other[x_key] >= point[x_key]
            and other[y_key] >= point[y_key]
            and (other[x_key] > point[x_key] or other[y_key] > point[y_key])
            for j, other in enumerate(rows)
        )
    ]


def prepare(data: dict, scope: str) -> dict:
    ours = [quality(row, scope) for row in data["ours"] if row["branch"] in {"E", "P"}]
    e_points = sorted((p for p in ours if p["branch"] == "E"), key=lambda p: int(p["knob"][1:]))
    p_points = sorted((p for p in ours if p["branch"] == "P"), key=lambda p: int(p["knob"][1:]))
    e_q_best = max(e_points, key=lambda p: p["q_negative_logsumexp"])
    p_q_best = max(p_points, key=lambda p: p["q_negative_logsumexp"])
    externals = [quality(row, scope) for row in data["baselines"]]
    for point, row in zip(externals, data["baselines"]):
        point["literature"] = row.get("literature", False)
        point["speed_note"] = data["speed_note"]
    external_frontier = frontier([p for p in externals if p["literature"]], "dino_c", "dino_s")
    joint_frontier = frontier(ours, "dino_c", "dino_s")
    balanced_e = max(e_points, key=lambda p: p["balanced_log_composite"])
    balanced_p = max(p_points, key=lambda p: p["balanced_log_composite"])
    return {
        "scope": scope,
        "scope_note": "All750 = 600 Cross + 150 Same from the same cached outputs." if scope == "all750" else "Cross600 uses cross-style tasks only.",
        "q_formula": "Q = -log(exp(-10 * mean(DINO-C)) + exp(-15 * mean(DINO-S)))",
        "balanced_composite_formula": "log(DINO-C) + 0.5 * (log(DINO-S) + log(CSD target Top-1 rate))",
        "ours": ours,
        "independent_q_best": {"E": e_q_best, "P": p_q_best},
        "speed_panel_best": {"E": e_q_best, "P": p_q_best},
        "speed_panel_metric": "q_negative_logsumexp",
        "balanced_best": {"E": balanced_e, "P": balanced_p},
        "external": externals,
        "external_literature_frontier": external_frontier,
        "ours_joint_frontier": joint_frontier,
        "samst_offscale": next(p for p in externals if p["name"] == "SaMST"),
        "incomplete_external_denominators": {
            p["name"]: p["n"] for p in externals if p["n"] not in {600, 750}
        },
        "speed_scope": "Reported speeds use different devices and timing contracts. Ours are loaded-model RTX 4090 B16; external reported speed is descriptive, not a matched hardware comparison.",
        "other_scope_warning": "Do not treat this score or scope as interchangeable with the other Q/composite definition or evaluation scope.",
    }


def place_labels(fig: plt.Figure, axes: list) -> None:
    """Place short method labels inside each panel without covering markers."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in axes:
        labels = [text for text in ax.texts if isinstance(text, Annotation) and text.xycoords == "data"]
        bounds = ax.get_window_extent(renderer)
        occupied = [text.get_window_extent(renderer).padded(2) for text in ax.texts if text not in labels]
        if ax.get_legend() is not None:
            occupied.append(ax.get_legend().get_window_extent(renderer).padded(2))
        markers = []
        for collection in ax.collections:
            for coordinate in collection.get_offsets():
                x, y = collection.get_offset_transform().transform(coordinate)
                markers.append(Bbox.from_extents(x - 5, y - 5, x + 5, y + 5))
        for label in labels:
            original = label.get_position()
            candidates = [original] + [
                (dx * distance, dy * distance)
                for distance in (8, 15, 23, 34, 48, 62)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
            ]
            scored = []
            for offset in candidates:
                label.set_position(offset)
                label.set_ha("left" if offset[0] > 0 else "right" if offset[0] < 0 else "center")
                label.set_va("bottom" if offset[1] >= 0 else "top")
                box = label.get_window_extent(renderer).padded(2)
                outside = max(0, bounds.x0 + 2 - box.x0) + max(0, box.x1 - bounds.x1 + 2)
                outside += max(0, bounds.y0 + 2 - box.y0) + max(0, box.y1 - bounds.y1 + 2)
                score = outside * 10000 + sum(box.overlaps(block) for block in occupied) * 100000
                score += sum(box.overlaps(marker) for marker in markers) * 3000 + np.hypot(*offset)
                scored.append((score, offset, box, label.get_ha(), label.get_va()))
            _, offset, box, ha, va = min(scored, key=lambda item: item[0])
            label.set_position(offset)
            label.set_ha(ha)
            label.set_va(va)
            occupied.append(box)
            if np.hypot(*offset) > 18:
                ax.annotate("", label.xy, xytext=offset, textcoords="offset points",
                            arrowprops={"arrowstyle": "-", "color": label.get_color(), "lw": .55, "alpha": .6, "shrinkB": 5})


def draw_scope(result: dict) -> plt.Figure:
    scope = result["scope"]
    ours = result["ours"]
    externals = result["external"]
    e = [x for x in ours if x["branch"] == "E" and int(x["knob"][1:]) >= 40]
    p = [x for x in ours if x["branch"] == "P"]
    e_best, p_best = result["speed_panel_best"]["E"], result["speed_panel_best"]["P"]
    fig, axes = plt.subplots(1, 3, figsize=(17.4, 5.1), facecolor="white")
    ax_a, ax_b, ax_c = axes
    scope_label = "All750" if scope == "all750" else "Cross600"
    ax_a.set_title(f"(a) {scope_label} Content vs. Style Similarity", loc="left", fontweight="bold", pad=12)
    ax_b.set_title(f"(b) {scope_label} Content vs. Style Specificity", loc="left", fontweight="bold", pad=12)
    ax_c.set_title("(c) Speed vs. Negative-log Quality", loc="left", fontweight="bold", pad=12)

    for ax, ykey, ylabel in ((ax_a, "dino_s", "DINO-S (Style) ↑"), (ax_b, "target_top1_percent", "CSD Target Top-1 (%) ↑")):
        ax.set_xlim(0.19, 1.045)
        ax.grid(True, color="#CFD6DC", alpha=0.45, linewidth=0.65, linestyle="--")
        ax.set_xlabel("DINO-C (Content) ↑", fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        if ykey == "dino_s":
            ax.set_ylim(0.325, 0.65)
            ax.set_yticks(np.arange(0.35, 0.631, 0.05))
            identity = next(point for point in externals if point["name"] == "SD-Turbo")["dino_s"]
            ax.axhline(identity, color=RED, ls=(0, (5, 3)), lw=1, alpha=.8)
            ax.text(.98, identity + .005, f"Identity {identity:.3f}", transform=ax.get_yaxis_transform(), ha="right", color=RED, fontsize=7)
        else:
            ax.set_ylim(-1, 103)
            ax.set_yticks(np.arange(0, 101, 20))
            identity = next(point for point in externals if point["name"] == "SD-Turbo")["target_top1_percent"]
            ax.axhline(identity, color=RED, ls="--", lw=1, alpha=.8)
            ax.text(.98, identity + 1.5, f"Identity {identity:g}%", transform=ax.get_yaxis_transform(), ha="right", color=RED, fontsize=7)
        ax.axvline(.219, color=RED, ls=(0, (5, 3)), lw=1, alpha=.7)

    # External methods keep their registered scope and denominator. SaMST is placed outside the axes below-left.
    quality_label_offsets = {
        "StyleID": ((8, 2), (8, 2)),
        "StyleShot": ((-8, -15), (8, 5)),
        "StyTr2": ((-6, -15), (-7, -15)),
        "AesPA": ((-8, -15), (-20, -14)),
        "Seedream 4.5": ((-8, -17), (-8, -17)),
        "Hist2Style": ((-6, -16), (-6, -15)),
        "Qwen-Image-2.1-Turbo": ((-10, 13), (10, 9)),
        "AdaIN": ((8, 3), (8, 3)),
        "CUT": ((-8, -12), (-8, 7)),
        "SaMAM": ((-8, 9), (-8, -12)),
        "SD-Turbo": ((-8, 10), (-8, -12)),
        "StyleGallery": ((8, 10), (-8, -12)),
    }
    for point in externals:
        is_stylegallery = point["name"] == "StyleGallery"
        marker, color = ("*", PURPLE) if is_stylegallery else (("D", AMBER) if point["name"] in {"Seedream 4.5", "Qwen-Image-2.1-Turbo"} else ("s", BLUE))
        size = 110 if is_stylegallery else 42
        if point["name"] != "SaMST":
            ax_a.scatter(point["dino_c"], point["dino_s"], marker=marker, s=size, color=color, edgecolors="white", linewidths=.5, zorder=4)
            ax_b.scatter(point["dino_c"], point["target_top1_percent"], marker=marker, s=size, color=color, edgecolors="white", linewidths=.5, zorder=4)
        if point["name"] in quality_label_offsets:
            label = "Qwen-Img-2.1T" if point["name"] == "Qwen-Image-2.1-Turbo" else point["name"]
            if point["n"] not in {600, 750}:
                label += "†"
            offsets = quality_label_offsets[point["name"]]
            for ax, yvalue, offset in ((ax_a, point["dino_s"], offsets[0]), (ax_b, point["target_top1_percent"], offsets[1])):
                ax.annotate(label, (point["dino_c"], yvalue), xytext=offset, textcoords="offset points", color=color, fontsize=7.5, fontweight="bold" if is_stylegallery else "normal")

    for ax, ykey in ((ax_a, "dino_s"), (ax_b, "target_top1_percent")):
        for branch_points, color, marker in ((e, E_COLOR, "D"), (p, TEAL, "o")):
            ordered = sorted(branch_points, key=lambda x: int(x["knob"][1:]))
            ax.plot([x["dino_c"] for x in ordered], [x[ykey] for x in ordered], color=color, lw=2, marker=marker, markersize=4.5, markeredgecolor="white", markeredgewidth=.5, zorder=3)
        public = frontier([point for point in externals if point["literature"] and point["name"] != "SaMST"], "dino_c", ykey)
        public.sort(key=lambda x: x["dino_c"])
        ax.plot([x["dino_c"] for x in public], [x[ykey] for x in public], color="#718096", lw=1.3, ls="--", zorder=1)
        joint = sorted(frontier(e + p, "dino_c", ykey), key=lambda x: x["dino_c"])
        ax.plot([x["dino_c"] for x in joint], [x[ykey] for x in joint], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=2)
        ax.scatter(e_best["dino_c"], e_best[ykey], s=75, marker="D", color=E_COLOR, edgecolors="white", linewidth=1.0, zorder=6)
        ax.scatter(p_best["dino_c"], p_best[ykey], s=75, marker="o", color=TEAL, edgecolors="white", linewidth=1.0, zorder=6)
        for point, color in ((p[-1], TEAL), (e[-1], E_COLOR)):
            label = f"P s={int(point['knob'][1:])/100:.2f}" if point["branch"] == "P" else f"E λ={int(point['knob'][1:])/100:.2f}"
            ax.annotate(label, (point["dino_c"], point[ykey]), xytext=(8, 8), textcoords="offset points", color=color, fontsize=8, fontweight="bold")

    for ax in (ax_a, ax_b):
        samst = result["samst_offscale"]
        ax.scatter(-.04, -.205, transform=ax.transAxes, s=32, marker="s", color=BLUE, clip_on=False, zorder=5)
        ax.text(-.01, -.205, f"SaMST off-scale  C={samst['dino_c']:.3f}, " + (f"S={samst['dino_s']:.3f}" if ax is ax_a else f"Top-1={samst['target_top1_percent']:.1f}%"), transform=ax.transAxes, color=BLUE, fontsize=7.5, va="center", clip_on=False)

    # Each branch contributes one measured maximum, so there is no vertical sweep at fixed speed.
    ax_c.set_xscale("log")
    ax_c.grid(True, which="major", color="#CFD6DC", alpha=.45, linewidth=.65, linestyle="--")
    ax_c.set_xlabel("RGB→RGB Throughput (img/s, log) ↑", fontweight="bold")
    ax_c.set_ylabel("Negative-log Composite Q ↑", fontweight="bold")
    speed_q = [point["q_negative_logsumexp"] for point in externals if point["throughput_img_s"] is not None] + [e_best["q_negative_logsumexp"], p_best["q_negative_logsumexp"]]
    ax_c.set_ylim(min(speed_q) - .32, max(speed_q) + .48)
    ax_c.set_xlim(0.022, 65)
    ax_c.set_xticks([0.03, 0.1, 1, 10, 50], labels=["0.03", "0.1", "1", "10", "50"])
    speed_label_offsets = {
        "StyleID": (7, 7), "StyleShot": (7, -14), "StyTr2": (-7, 9),
        "Seedream 4.5": (7, -17), "StyleGallery": (6, 9),
        "Qwen-Image-2.1-Turbo": (8, 9),
        "CUT": (7, -16), "SaMAM": (7, 9), "AesPA": (7, -16), "Hist2Style": (7, -15),
    }
    for point in externals:
        if point["throughput_img_s"] is None:
            continue
        q = point["q_negative_logsumexp"]
        marker, color = ("*", PURPLE) if point["name"] == "StyleGallery" else (("D", AMBER) if point["name"] in {"Seedream 4.5", "Qwen-Image-2.1-Turbo"} else ("s", BLUE))
        ax_c.scatter(point["throughput_img_s"], q, marker=marker, s=110 if marker == "*" else 42, color=color, edgecolors="white", linewidths=.5, zorder=4)
        if point["name"] not in speed_label_offsets:
            continue
        label = "Qwen-Img-2.1T" if point["name"] == "Qwen-Image-2.1-Turbo" else point["name"]
        if point["n"] not in {600, 750}:
            label += "†"
        offsets = speed_label_offsets[point["name"]]
        ax_c.annotate(label, (point["throughput_img_s"], q), xytext=offsets, textcoords="offset points", ha="right" if offsets[0] < 0 else "left", color=PURPLE if label == "StyleGallery" else color, fontweight="bold" if label == "StyleGallery" else "normal", fontsize=8 if label == "StyleGallery" else 7.4)
    for point, color in ((e_best, E_COLOR), (p_best, TEAL)):
        ax_c.scatter(point["throughput_img_s"], point["q_negative_logsumexp"], marker="D" if point["branch"] == "E" else "o", s=100, color=color, edgecolors="white", linewidth=1.0, zorder=7)
        label = f"E λ={int(point['knob'][1:])/100:.2f}" if point["branch"] == "E" else f"P s={int(point['knob'][1:])/100:.2f}"
        label += f"  Q={point['q_negative_logsumexp']:.3f}"
        ax_c.annotate(label, (point["throughput_img_s"], point["q_negative_logsumexp"]), xytext=(-8, 12) if point["branch"] == "P" else (-8, -18), textcoords="offset points", color=color, fontsize=8, fontweight="bold")
    ax_c.text(.035, .035, "One measured Q-maximum per core; no strength sweep", transform=ax_c.transAxes, fontsize=7.0, color=GREY)

    legend = [
        Line2D([], [], color=TEAL, marker="o", lw=2, label="CLEAVE P (E→A3→P)"),
        Line2D([], [], color=E_COLOR, marker="D", lw=2, label="CLEAVE E (λ≥0.40)"),
        Line2D([], [], color=INK, ls=(0, (4, 3)), lw=1.4, label="Joint frontier"),
        Line2D([], [], color="#64748b", ls="--", lw=1.3, label="Literature front"),
    ]
    ax_a.legend(handles=legend, loc="upper right", ncol=2, frameon=False, fontsize=7.2, columnspacing=1.0, handlelength=2)
    scope_text = "All750 = 0.8 × Cross600 + 0.2 × Same150" if scope == "all750" else "Cross600 only; same-style controls excluded"
    denominators = "StyleShot 745/750, Seedream 720/750" if scope == "all750" else "StyleShot 596/600, Seedream 576/600"
    fig.text(.52, .028, f"{scope_text}.  Q = −ln[exp(−10C) + exp(−15S)].  † {denominators}.", ha="center", color=GREY, fontsize=7.5)
    fig.text(.52, .001, "Ours: loaded-model RTX 4090 B16. External: reported setups; hardware and timing differ.", ha="center", color=GREY, fontsize=7.5)
    fig.subplots_adjust(left=.045, right=.99, top=.915, bottom=.23, wspace=.31)
    place_labels(fig, list(axes))
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    source_bytes = SOURCE.read_bytes()
    data = json.loads(source_bytes)
    results = {scope: prepare(data, scope) for scope in ("all750", "cross600")}
    results["source_sha256"] = hashlib.sha256(source_bytes).hexdigest()
    results["generated_from"] = "docs/performance/protocol_comparison/comparison.json"
    results["notes"] = [
        "ICME first-page triptych layout; the speed panel uses negative-log-sum-exp Q as requested, not the paper's balanced log-composite.",
        "The speed panel contains one discrete Q-maximum for each production branch, without strength-sweep lines or a connecting envelope.",
        "E lambda 0.25 is omitted from the quality-panel display, matching the paper's active range lambda >= 0.40; all measured points remain in this JSON.",
        "Identity floors use the SD-Turbo control within each scope: All750 DINO-S 0.411641 and Top-1 20%; Cross600 DINO-S 0.363344 and Top-1 0.5%.",
    ]
    (OUT / "pareto_points.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for scope in ("all750", "cross600"):
        figure = draw_scope(results[scope])
        suffix = "" if scope == "all750" else "_cross600"
        figure.savefig(OUT / f"pareto_overview{suffix}.svg", facecolor="white", metadata={"Title": f"CLEAVE Pareto {scope}"}, bbox_inches="tight")
        figure.savefig(OUT / f"pareto_overview{suffix}.png", dpi=240, facecolor="white", bbox_inches="tight")
        plt.close(figure)
    # The two-page PDF preserves the requested All750 first-page narrative and its separate Cross600 view.
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(OUT / "pareto_overview.pdf") as pdf:
        for scope in ("all750", "cross600"):
            figure = draw_scope(results[scope])
            pdf.savefig(figure, facecolor="white", bbox_inches="tight")
            plt.close(figure)
    all_svg = (OUT / "pareto_overview.svg").read_text(encoding="utf-8")
    all600_svg = (OUT / "pareto_overview_cross600.svg").read_text(encoding="utf-8")
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CLEAVE 三联Pareto工作点</title><style>body{{font-family:Arial,sans-serif;max-width:1500px;margin:28px auto;padding:0 22px;color:#172b3a}}h1{{font-size:27px}}h2{{margin-top:48px}}svg{{display:block;width:100%;height:auto}}.note{{color:#526172;line-height:1.6}}code{{background:#eef3f5;padding:2px 4px}}</style><h1>CLEAVE：质量、速度与实测最佳工作点</h1><p class="note">沿用 ICME 首页三联布局，速度面板改用负对数综合分 Q = −ln[exp(−10C)+exp(−15S)]，仅保留 E/P 各自最高的一个实测点，不连线。All750：E λ=.75，Q=6.848799；P s=.65，Q=6.995913。论文原有 balanced log-composite 定义不同，保留于数据 JSON。速度来自不同硬件和计时设置，不作匹配加速声明。</p><h2>All750</h2>{all_svg}<p class="note">StyleShot为745/750有效项，Seedream 4.5为720/750。SaMST在两张质量面板中移至图外左下，标注真实读数。质量曲线的 E 显示范围为 λ≥.40，与论文一致；源 JSON 保留所有实测工作点。</p><h2>Cross600</h2>{all600_svg}</html>'''
    (OUT / "pareto_overview.html").write_text(html, encoding="utf-8")
    print(json.dumps({"source_sha256": results["source_sha256"], "speed_panel_best": {branch: {"knob": point["knob"], "q": point["q_negative_logsumexp"]} for branch, point in results["all750"]["speed_panel_best"].items()}, "output": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
