#!/usr/bin/env python3
"""Generate ICME 2027 figures:
  1. fig1_cleave_pareto.{pdf,png,svg}: All750 Pareto comparison (E-Core active range lambda >= 0.40)
  2. fig2_mechanistic_evidence.{pdf,png,svg}: Four-group controlled mechanistic ablations
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox
import numpy as np

ICME_DIR = Path(__file__).resolve().parents[1]
REPO = ICME_DIR.parent
FIG_DIR = ICME_DIR / "figures"
COMP_JSON = REPO / "docs/performance/protocol_comparison/comparison.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.eval.pareto import frontier_indices

INK = "#0f172a"
TEAL = "#0d9488"
TEAL_DARK = "#115e59"
FINAL_GRN = "#059669"
FINAL_DARK = "#064e3b"
AMBER = "#d97706"
CRIMSON = "#be123c"
BLUE = "#3f77aa"
PURPLE = "#7c3aed"
BG = "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.0,
    "axes.labelsize": 8.6,
    "axes.titlesize": 9.1,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _auto_bounds(values: list[float], *, log: bool = False, pad_lo: float = 0.06, pad_hi: float = 0.08) -> tuple[float, float]:
    lo, hi = min(values), max(values)
    if log:
        llo, lhi = np.log10(lo), np.log10(hi)
        span = max(1e-3, lhi - llo)
        return float(10 ** (llo - pad_lo * span)), float(10 ** (lhi + pad_hi * span))
    span = max(1e-6, hi - lo)
    return float(lo - pad_lo * span), float(hi + pad_hi * span)


def _place_labels(figure, axes):
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis in axes:
        labels = [text for text in axis.texts if isinstance(text, Annotation)
                  and text.xycoords == "data" and text.get_text()]
        occupied = [text.get_window_extent(renderer).padded(2) for text in axis.texts
                    if text not in labels and text.get_visible() and text.get_text()]
        legend = axis.get_legend()
        if legend is not None:
            occupied.append(legend.get_window_extent(renderer).padded(2))
        markers = []
        for collection in axis.collections:
            for coordinate in collection.get_offsets():
                pixel = collection.get_offset_transform().transform(coordinate)
                markers.append(Bbox.from_extents(pixel[0] - 5, pixel[1] - 5,
                                                pixel[0] + 5, pixel[1] + 5))
        bounds = axis.get_window_extent(renderer)
        for label in labels:
            original = label.get_position()
            candidates = [original]
            for distance in (7, 14, 22, 32, 45, 60):
                candidates.extend((horizontal * distance, vertical * distance)
                                  for horizontal, vertical in ((1, 0), (-1, 0), (0, 1), (0, -1),
                                                               (1, 1), (-1, 1), (1, -1), (-1, -1)))
            best = None
            for offset in candidates:
                label.set_position(offset)
                label.set_horizontalalignment("left" if offset[0] > 0 else "right"
                                              if offset[0] < 0 else "center")
                label.set_verticalalignment("bottom" if offset[1] >= 0 else "top")
                box = label.get_window_extent(renderer).padded(2)
                outside = max(0, bounds.x0 + 2 - box.x0) + max(0, box.x1 - bounds.x1 + 2)
                outside += max(0, bounds.y0 + 2 - box.y0) + max(0, box.y1 - bounds.y1 + 2)
                collisions = sum(box.overlaps(block) for block in occupied)
                marker_hits = sum(box.overlaps(marker) for marker in markers)
                score = outside * 10000 + collisions * 100000 + marker_hits * 3000
                score += float(np.hypot(*offset)) + 0.2 * float(np.hypot(
                    offset[0] - original[0], offset[1] - original[1]))
                if best is None or score < best[0]:
                    best = (score, offset, box, label.get_ha(), label.get_va())
            _, offset, box, horizontal_alignment, vertical_alignment = best
            label.set_position(offset)
            label.set_ha(horizontal_alignment)
            label.set_va(vertical_alignment)
            occupied.append(box)
            if np.hypot(*offset) > 18:
                axis.annotate("", xy=label.xy, xytext=offset, textcoords="offset points",
                              arrowprops={"arrowstyle": "-", "color": label.get_color(),
                                          "linewidth": 0.55, "alpha": 0.7, "shrinkA": 2,
                                          "shrinkB": 5}, zorder=4)


def _bss(dc: float | None, ds: float | None, t1: float | None,
         s0: float = 0.411641, t0: float = 0.20) -> float | None:
    if dc is None or ds is None or t1 is None:
        return None
    t_norm = (t1 / 100.0 - t0) / (1.0 - t0)
    return float(-0.2 * np.log((np.exp(-5.0 * dc) + np.exp(-20.0 * (ds - s0)) + np.exp(-5.0 * t_norm)) / 3.0))


def plot_fig1_all750_pareto() -> None:
    """All750 Pareto triptych excluding trivial near-identity E l=0.25."""
    data = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    scope = "all750"
    ours_raw = []
    for p in data["ours"]:
        # Exclude trivial near-identity lambda=0.25 so curves stay cleanly focused on active stylization
        if p["branch"] == "E" and p["knob"] == "l025":
            continue
        sc = dict(p["scopes"][scope])
        # Switch reported speed to warm RTX 3060 TensorRT FP16 (B4: 61.15/160.87 ms)
        sc["ips"] = 1000.0 / 61.15 if p["branch"] == "E" else 1000.0 / 160.87
        sc["bss"] = _bss(sc.get("dc"), sc.get("ds"), sc.get("t1"))
        ours_raw.append({**p, **sc})

    baselines = []
    for p in data["baselines"]:
        sc = dict(p["scopes"][scope])
        sc["bss"] = _bss(sc.get("dc"), sc.get("ds"), sc.get("t1"))
        baselines.append({**p, **sc})

    comparison = data["comparison"][scope]
    for branch, ykey in (("P", "t1"), ("P", "ds")):
        point = next(p for p in ours_raw if p["branch"] == branch and p["knob"] == "s085")
        point100 = next(p for p in ours_raw if p["branch"] == branch and p["knob"] == "s100")
        anchor = comparison["stylegallery"]["dc"]
        weight = (anchor - point["dc"]) / (point100["dc"] - point["dc"])
        value = point[ykey] + weight * (point100[ykey] - point[ykey])
        if ykey == "t1":
            comparison["ours_at_stylegallery_content_interpolated"][ykey] = value
            comparison["delta_top1_pp_at_stylegallery_content"] = value - comparison["stylegallery"][ykey]
        else:
            comparison["ours_at_stylegallery_content_interpolated"][ykey] = value
            comparison["delta_s_at_stylegallery_content"] = value - comparison["stylegallery"][ykey]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.45), facecolor=BG)
    layout = (
        ("dc", "ds", "DINO-C (Content) ↑", "DINO-S (Style) ↑", "(a) All750 Content vs. Style Similarity"),
        ("dc", "t1", "DINO-C (Content) ↑", "CSD Top-1 (%) ↑", "(b) All750 Content vs. Style Specificity"),
        ("ips", "bss", "Throughput (img/s, log) ↑", "Balanced Stylization Score (BSS) ↑", "(c) All750 Quality (BSS) vs. Speed"),
    )
    core_colors = {"P": FINAL_GRN, "E": TEAL}
    env_col = "#1e293b"

    for panel, (ax, (xkey, ykey, xlabel, ylabel, title)) in enumerate(zip(axes, layout)):
        avail = [p for p in baselines if p.get(xkey) is not None]
        off_scale = [p for p in avail if panel == 0 and p["name"] == "SaMST"]
        avail = [p for p in avail if p not in off_scale]

        disp_ours = ours_raw if panel < 2 else [
            p for p in ours_raw if p["knob"] in ("l050", "l075", "l090", "l100", "s085", "s100")
        ]

        public = [p for p in avail if p.get("literature")]
        lit_idx = frontier_indices([(p[xkey], p[ykey]) for p in public])
        lit_front = [public[i] for i in lit_idx]
        ax.plot([p[xkey] for p in lit_front], [p[ykey] for p in lit_front],
                "--", color="#64748b", lw=1.35, zorder=1)

        best_idx = frontier_indices([(p[xkey], p[ykey]) for p in disp_ours])
        best_front = [disp_ours[i] for i in best_idx]

        for b, col in core_colors.items():
            curve = sorted([p for p in disp_ours if p["branch"] == b], key=lambda p: int(p["knob"][1:]))
            if panel < 2:
                ax.plot([p[xkey] for p in curve], [p[ykey] for p in curve],
                        color=col, lw=2.1, marker="o" if b == "P" else "D",
                        markersize=4.2, markeredgecolor="white", markeredgewidth=0.55, zorder=3)
        ax.plot([p[xkey] for p in best_front], [p[ykey] for p in best_front],
                color=env_col, lw=1.55, linestyle=(0, (4, 3)), zorder=4)

        if panel < 2:
            for xv in (0.52, 0.78):
                ax.axvline(xv, color="#94a3b8", lw=0.85, ls=(0, (3, 3)), alpha=0.65, zorder=1)
            for rx, rlabel in ((0.355, "Deep-Redraw"), (0.650, "Balanced Midrange"), (0.890, "High-Content")):
                ax.annotate(rlabel, xy=(rx, 0.895), xycoords=("data", "axes fraction"),
                            ha="center", va="center", fontsize=6.7, fontweight="bold", color="#475569",
                            bbox=dict(boxstyle="round,pad=0.16", fc="#f8fafc", ec="#e2e8f0", lw=0.6), zorder=2)
            if panel == 0:
                ax.axhline(0.4116, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
                ax.annotate("Identity floor 0.412", xy=(0.74, 0.4116), xycoords=("data", "data"),
                            xytext=(0, -10), textcoords="offset points", ha="center", va="top",
                            fontsize=6.9, color=CRIMSON)
            else:
                ax.axhline(20.0, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
                ax.annotate("Identity floor 20.0%", xy=(0.45, 20.0), xycoords=("data", "data"),
                            xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.1, color=CRIMSON)

            if panel == 0:
                anchor = comparison["stylegallery"]["dc"]
                matched_style = comparison["ours_at_stylegallery_content_interpolated"]["ds"]
                ax.scatter(anchor, matched_style, marker="D", s=45, color=FINAL_GRN,
                           edgecolors="white", linewidths=.65, zorder=7)
                ax.annotate("P @ StyleGallery C", (anchor, matched_style), xytext=(8, -13),
                            textcoords="offset points", fontsize=7.2, color=FINAL_DARK)
            if panel == 1:
                anchor = comparison["stylegallery"]["dc"]
                matched_top1 = comparison["ours_at_stylegallery_content_interpolated"]["t1"]
                ax.scatter(anchor, matched_top1, marker="D", s=45, color=FINAL_GRN,
                           edgecolors="white", linewidths=.65, zorder=7)
                ax.annotate("P @ SG C: 70.55", (anchor, matched_top1), xytext=(-8, -15),
                            textcoords="offset points", ha="right", fontsize=7.2, color=FINAL_DARK)

        for p in avail:
            is_sg = p["name"] == "StyleGallery"
            is_seed = p["name"] == "Seedream 4.5"
            is_qwen = p["name"] == "Qwen-Image-2.1-Turbo"
            col = PURPLE if (is_sg or is_seed) else "#b45f06" if is_qwen else BLUE
            ax.scatter(p[xkey], p[ykey], s=120 if is_sg else 62 if is_qwen else 38,
                       marker="*" if is_sg else "D" if (is_seed or is_qwen) else "s",
                       facecolors=col if p["name"] in ("CUT", "SD-Turbo") else "white",
                       edgecolors=col, linewidths=1.1, zorder=5)
            lbl = "AesPA-Net" if p["name"] == "AesPA" else ("SaMam" if p["name"] == "SaMAM" else p["name"])
            if p["n"] != 750:
                lbl += "†"
            if lbl == "Qwen-Image-2.1-Turbo":
                lbl = "Qwen-Img-2.1T"
            off = (5, 6)
            if panel == 0:
                off = {"CUT": (-6, -16), "Hist2Style": (-5, -26), "SaMam": (-7, 8),
                       "AesPA-Net": (5, -13), "StyTr2": (-8, 7), "StyleGallery": (6, 10),
                       "Seedream 4.5†": (-6, -13), "Qwen-Img-2.1T": (-6, -12),
                       "StyleID": (5, -12)}.get(lbl, off)
            elif panel == 1:
                off = {"CUT": (-6, -16), "Hist2Style": (-6, 10), "SaMam": (-8, 6),
                       "SD-Turbo": (-12, -20), "StyleGallery": (-5, -20),
                       "Seedream 4.5†": (-14, -12), "Qwen-Img-2.1T": (7, 9),
                       "StyleID": (5, -12), "StyTr2": (-5, 7)}.get(lbl, off)
            else:
                off = {"StyleGallery": (7, -3), "Qwen-Img-2.1T": (8, -6),
                       "Seedream 4.5†": (5, -8), "StyleShot†": (6, -11), "StyTr2": (5, 5),
                       "StyleID": (5, -8), "AesPA-Net": (5, 5), "Hist2Style": (-5, 5),
                       "CUT": (6, -3), "SaMam": (5, 4)}.get(lbl, (5, 4))
            ha = "center" if (panel == 2 and off[0] == 0) else ("right" if off[0] < 0 else "left")
            ax.annotate(lbl, (p[xkey], p[ykey]), xytext=off, textcoords="offset points",
                        ha=ha, fontsize=7.7, color=col, fontweight="bold" if is_sg else "normal")

        for p in best_front:
            ax.scatter(p[xkey], p[ykey], s=38, marker="o" if p["branch"] == "P" else "D",
                       c=core_colors[p["branch"]], edgecolors="white", linewidths=0.65, zorder=6)
        for p in disp_ours:
            if panel == 2 or p["knob"] in ("l040", "l075", "l100", "s085", "s100", "s150"):
                amt = int(p["knob"][1:]) / 100.0
                lbl = f"P s={amt:.2f}" if p["branch"] == "P" else f"E λ={amt:.2f}"
                off = (7, 10) if p["branch"] == "E" else (6, 6)
                if panel == 0 and p["knob"] == "l040":
                    off = (7, -11)
                elif panel == 0 and p["knob"] == "l100":
                    off = (-8, -14)
                elif panel == 0 and p["knob"] == "s100":
                    off = (-7, 9)
                elif panel == 0 and p["knob"] == "s150":
                    off = (7, 9)
                elif panel == 1 and p["knob"] == "s150":
                    off = (7, -8)
                elif panel == 1 and p["knob"] == "l100":
                    off = (-7, 9)
                elif panel == 1 and p["knob"] == "s085":
                    off = (8, -9)
                if panel == 2:
                    off = (-7, 6) if p["branch"] == "P" else (7, -4)
                ax.annotate(lbl, (p[xkey], p[ykey]), xytext=off, textcoords="offset points",
                            fontsize=7.6, color=core_colors[p["branch"]],
                            ha="right" if off[0] < 0 else "left", fontweight="bold")

        ax.text(0.025, 0.985, title, transform=ax.transAxes, fontsize=9.3, fontweight="bold", va="top", color=INK)
        ax.set_xlabel(xlabel, fontweight="bold")
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        if panel == 2:
            ax.axhline(0.0804, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
            ax.annotate("Identity BSS 0.080", xy=(0.02, 0.0804), xycoords=("axes fraction", "data"),
                        xytext=(4, 4), textcoords="offset points", ha="left", fontsize=7.0, color=CRIMSON)
            ax.text(0.46, 0.865, "189×–497× Faster than StyleGallery\n#1 BSS: 0.6396 vs. 0.5944",
                    transform=ax.transAxes, ha="center", va="center", fontsize=6.9, fontweight="bold",
                    color=FINAL_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#ecfdf5", ec="#a7f3d0", lw=0.7), zorder=7)
            ax.set_xscale("log")
            all_x = [p[xkey] for p in avail] + [p[xkey] for p in disp_ours]
            all_y = [p[ykey] for p in avail] + [p[ykey] for p in disp_ours] + [0.0804]
            ax.set_xlim(*_auto_bounds(all_x, log=True, pad_lo=0.07, pad_hi=0.10))
            ax.set_ylim(*_auto_bounds(all_y, log=False, pad_lo=0.08, pad_hi=0.25))
        else:
            all_x = [p[xkey] for p in avail] + [p[xkey] for p in ours_raw]
            all_y = [p[ykey] for p in avail] + [p[ykey] for p in ours_raw] + ([0.4116] if panel == 0 else [20.0])
            ax.set_xlim(*_auto_bounds(all_x, log=False, pad_lo=0.05, pad_hi=0.06))
            ax.set_ylim(*_auto_bounds(all_y, log=False, pad_lo=0.07, pad_hi=0.25))
        if off_scale:
            p = off_scale[0]
            ax.scatter(-0.045, -0.05, transform=ax.transAxes, marker="s", s=30, color=BLUE, clip_on=False, zorder=5)
            ax.annotate(f"SaMST off-scale\nC={p['dc']:.3f}, S={p['ds']:.3f}",
                        xy=(-0.045, -0.05), xycoords="axes fraction", xytext=(8, -2),
                        textcoords="offset points", fontsize=6.7, color=BLUE,
                        ha="left", va="top", annotation_clip=False)

    handles = [
        Line2D([], [], color=FINAL_GRN, marker="o", lw=2.0, label="HELIOS P (E→A3→P)"),
        Line2D([], [], color=TEAL, marker="D", lw=2.0, label="HELIOS E (1-NFE, λ≥0.40)"),
        Line2D([], [], color=env_col, ls=(0, (4, 3)), lw=1.5, label="Joint frontier"),
        Line2D([], [], color="#64748b", ls="--", lw=1.35, label="Literature front"),
        Line2D([], [], color=BLUE, marker="s", markerfacecolor="white", lw=0, label="Online reference"),
    ]
    axes[0].legend(handles=handles, ncol=1, loc="lower left", bbox_to_anchor=(0.105, 0.03),
                   frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0",
                   fontsize=6.9, handlelength=1.6)
    axes[1].text(0.025, 0.02, "† StyleShot 745/750 · Seedream 720/750",
                 transform=axes[1].transAxes, fontsize=6.9, color="#475569")
    axes[2].text(0.025, 0.02, "Warm RTX 3060 TRT FP16 (ours) vs. reported baseline speeds",
                 transform=axes[2].transAxes, fontsize=6.9, color="#475569")
    fig.subplots_adjust(left=0.048, right=0.99, top=0.96, bottom=0.16, wspace=0.25)
    _place_labels(fig, list(axes))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"fig1_cleave_pareto.{ext}", dpi=260 if ext == "png" else None, facecolor="white")
    plt.close(fig)
    print("[ICME Fig] Saved fig1_cleave_pareto.{pdf,png,svg}")


def plot_fig2_mechanistic_evidence() -> None:
    """Four groups of controlled causal & ablation evidence (P1/P2/P3/P9b/P9e/Stage-C)."""
    fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.15), facecolor=BG)

    # (a) Conditioning Filter (P3/P4 Gram probe)
    ax = axes[0]
    labels_a = ["Raw\nCNX", "PCA\n32", "Whiten\n32", "Stiefel\nQ32"]
    vals_a = [91.33, 95.00, 95.67, 20.67]
    cols_a = ["#94a3b8", "#64748b", CRIMSON, TEAL]
    bars = ax.bar(range(4), vals_a, width=0.56, color=cols_a, edgecolor=INK, lw=0.85, zorder=4)
    ax.axhline(20.0, color="#64748b", lw=1.1, ls="--", zorder=2)
    for b, v in zip(bars, vals_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color=TEAL_DARK if v < 30 else INK)
    ax.text(3.0, 44.0, "20% Chance\nProbe after Stiefel", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color=TEAL_DARK,
            bbox=dict(boxstyle="round,pad=0.2", fc="#f0fdfa", ec="#99f6e4", lw=0.7))
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels_a, fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("5-Way Gram Probe Acc. (%)", fontweight="bold")
    ax.set_title("(a) Filter I: Gram Suppression", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (b) Draft & A3 Break Source-Lock (P1 fixed P s=1.00)
    ax = axes[1]
    labels_b = ["Src\nz_s", "Src+\nChroma", "E\nDraft", "E+A3\n(Final)", "Wrong\nDraft"]
    vals_b = [10.17, 17.17, 66.17, 69.00, 3.67]
    cols_b = ["#cbd5e1", "#94a3b8", TEAL, FINAL_GRN, CRIMSON]
    bars = ax.bar(range(5), vals_b, width=0.58, color=cols_b, edgecolor=INK, lw=0.85, zorder=4)
    for b, v in zip(bars, vals_b):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=FINAL_DARK if v > 60 else INK)
    ax.annotate("+49.0pp\n(vs Chroma)", xy=(2, 66.17), xytext=(0.65, 53.0),
                fontsize=6.9, fontweight="bold", color=TEAL_DARK, ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.1))
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels_b, fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, 82)
    ax.set_ylabel("Cross600 CSD Top-1 (%) @ s=1.0", fontweight="bold")
    ax.set_title("(b) Draft + A3 Break Source-Lock", fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (c) Capacity & Dual-Core Specialization (C0 22.3M, C2 44.5M, P9e Unified58M)
    ax = axes[2]
    x_c = np.arange(2)
    w_c = 0.26
    v_22m = [68.19, 76.00]
    v_u58 = [55.63, 74.67]
    v_44m = [76.47, 91.17]
    b1 = ax.bar(x_c - w_c, v_22m, width=w_c, label="22.3M P (C0)", color="#94a3b8", edgecolor=INK, lw=0.8, zorder=4)
    b2 = ax.bar(x_c,       v_u58, width=w_c, label="58.0M Shared (P9e)", color=AMBER, edgecolor=INK, lw=0.8, zorder=4)
    b3 = ax.bar(x_c + w_c, v_44m, width=w_c, label="44.5M P + 11.1M E", color=FINAL_GRN, edgecolor=INK, lw=0.8, zorder=4)
    for group in (b1, b2, b3):
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(x_c)
    ax.set_xticklabels(["Matched-C\n(DINO-C=0.50)", "Strong Redraw\n(s=1.50)"], fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("CSD Top-1 Accuracy (%)", fontweight="bold")
    ax.set_title("(c) Capacity & Specialization", fontweight="bold")
    ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=6.4, loc="upper left")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    # (d) Compact S10B Decoder vs Full & FT SD-VAE (P9b identical P8 latents)
    ax = axes[3]
    x_d = np.arange(3)
    w_d = 0.25
    d0 = [50.50, 58.00, 82.83]
    d1 = [53.67, 63.50, 80.33]
    d2 = [57.83, 70.17, 91.17]
    ax.bar(x_d - w_d, d0, width=w_d, label="SD-VAE (49.5M)", color="#94a3b8", edgecolor=INK, lw=0.8, zorder=4)
    ax.bar(x_d,       d1, width=w_d, label="WikiArt-FT (49.5M)", color="#cbd5e1", edgecolor=INK, lw=0.8, zorder=4)
    r2 = ax.bar(x_d + w_d, d2, width=w_d, label="S10B (10.7M, 3.43×)", color=CRIMSON, edgecolor=INK, lw=0.8, zorder=4)
    for bar, base in zip(r2, d0):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%\n(+{h-base:.1f})", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=CRIMSON)
    ax.set_xticks(x_d)
    ax.set_xticklabels(["P8 s=0.85", "P8 s=1.00", "P8 s=1.50"], fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("CSD Top-1 Accuracy (%)", fontweight="bold")
    ax.set_title("(d) Compact S10B (Same Latents)", fontweight="bold")
    ax.legend(frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=6.4, loc="upper left")
    ax.grid(True, axis="y", ls=":", alpha=0.5)

    fig.tight_layout(pad=0.6)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"fig2_mechanistic_evidence.{ext}", dpi=280 if ext == "png" else None)
    plt.close(fig)
    print("[ICME Fig] Saved fig2_mechanistic_evidence.{pdf,png,svg}")


if __name__ == "__main__":
    plot_fig1_all750_pareto()
    plot_fig2_mechanistic_evidence()
