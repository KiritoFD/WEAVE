#!/usr/bin/env python3
"""Generate ICME 2027 figures:
  1. fig1_cleave_pareto.{pdf,png,svg}: All750 Pareto comparison (six E-Core and eight P-Core operating points)
  2. fig2_mechanistic_evidence.{pdf,png,svg}: Four-group controlled mechanistic ablations
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ICME_DIR = Path(__file__).resolve().parents[1]
REPO = ICME_DIR.parent
FIG_DIR = ICME_DIR / "figures"
FRONTIER_JSON = REPO / "docs/performance/data/paper_frontier_final.json"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from src.eval.pareto import frontier_indices

INK = "#0f172a"
TEAL = "#1567a1"
TEAL_DARK = "#134575"
FINAL_GRN = "#059669"
FINAL_DARK = "#065f46"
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


def _label(ax, text, x, y, offset, color, bold=False):
    dx, dy = offset
    leader = dict(arrowstyle="-", color=color, lw=0.65, shrinkA=1, shrinkB=5)
    ax.annotate(text, (x, y), xytext=offset, textcoords="offset points",
                ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center",
                fontsize=9.6, fontweight="bold" if bold else "normal", color=color,
                arrowprops=leader if np.hypot(dx, dy) > 13 else None, zorder=8)


def plot_fig1_all750_pareto() -> None:
    """Use measured All750 scores from the submission CSV and reported throughput."""
    frontier = json.loads(FRONTIER_JSON.read_text(encoding="utf-8"))
    bench = frontier["rtx3060_bench"]
    e_ips = next(r["e2e_ips"] for r in bench["e_only"] if r["batch_size"] == 4)
    p_ips = next(r["e2e_ips"] for r in bench["runs"] if r["bundle"] == "P00"
                 and r["cfg_mode"] == "2b_nostruct" and r["batch_size"] == 4)
    speed = {b["name"]: b["ips"] for b in frontier["baselines"]}
    speed.update({"HELIOS-E": e_ips, "HELIOS-P": p_ips})
    with (ICME_DIR / "submission/data/evaluation_results.csv").open(encoding="utf-8") as file:
        points = [
            {"name": r["method"], "ips": speed[r["method"]], "n": int(r["n"]),
             "strength": r["strength"], "dc": float(r["dino_c"]), "ds": float(r["dino_s"]),
             "t1": float(r["csd_top1_pct"]), "bss": float(r["bss"])}
            for r in csv.DictReader(file) if r["split"] == "All750"
        ]
    e_curve, p_k1_2b = (
        sorted((p for p in points if p["name"] == name), key=lambda p: float(p["strength"]))
        for name in ("HELIOS-E", "HELIOS-P")
    )
    baselines = [p for p in points if not p["strength"]]
    sg = next(p for p in baselines if p["name"] == "StyleGallery")
    anchor_c, sg_t1 = round(sg["dc"], 4), sg["t1"]
    # Keep the first crossing in strength order even when content reverses locally.
    a, b = next((a, b) for a, b in zip(p_k1_2b, p_k1_2b[1:])
                if (a["dc"] - anchor_c) * (b["dc"] - anchor_c) <= 0)
    weight = (anchor_c - a["dc"]) / (b["dc"] - a["dc"])
    new_2b_t1, new_2b_ds = (a[k] + weight * (b[k] - a[k]) for k in ("t1", "ds"))

    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.26), facecolor=BG)
    layout = (
        ("dc", "ds", "DINO-C (Content) ↑", "DINO-S (Style) ↑", "(a) Content vs. style similarity"),
        ("dc", "t1", "DINO-C (Content) ↑", "CSD Top-1 (%) ↑", "(b) Content vs. style specificity"),
        ("ips", "bss", "Throughput (img/s, log) ↑", "Balanced Stylization Score (BSS) ↑", "(c) BSS vs. throughput"),
    )
    env_col = "#1e293b"

    # Points for panel (c): E-only peak BSS and HELIOS E->P peak BSS
    c_points = []
    for curve, label in [(e_curve, "HELIOS-E λ"), (p_k1_2b, "HELIOS s")]:
        peak = max(curve, key=lambda x: x["bss"])
        c_points.append({**peak, "label": f"{label}={peak['strength']}"})

    ours_all_2d = e_curve + p_k1_2b
    # Label offsets in points for the fixed All750 panels.
    offsets = {
        "AdaIN": ((6, -6), (6, 7)),
        "CUT": ((-31, -20), (-10, 10), (5, -2)),
        "SaMST": ((5, 5), (5, 7)),
        "SaMAM": ((-36, -14), (-41, 3), (-6, 0)),
        "SD-Turbo": ((-3, -48), (-1, -11)),
        "StyleID": ((-8, 4), (-8, 3), (-6, -7)),
        "StyleShot": ((-6, 8), (-6, 4), (6, 8)),
        "StyTr2": ((-8, 5), (-7, 0), (-5, -8)),
        "AesPA": ((-8, 0), (-9, -4), (6, 4)),
        "Seedream 4.5": ((-8, -5), (-8, -6), (6, -3)),
        "StyleGallery": ((8, 6), (-8, 0), (6, 10)),
        "Hist2Style": ((-3, -31), (-32, 20), (0, 27)),
        "Qwen-Image-2.1-Turbo": ((12, 18), (11, 19), (0, -12)),
    }

    for panel, (ax, (xkey, ykey, xlabel, ylabel, title)) in enumerate(zip(axes, layout)):
        avail = [p for p in baselines if p[xkey] is not None]
        public = [p for p in avail if p["name"] != "SD-Turbo"]
        lit_idx = frontier_indices([(p[xkey], p[ykey]) for p in public])
        lit_front = [public[i] for i in lit_idx]
        ax.plot([p[xkey] for p in lit_front], [p[ykey] for p in lit_front],
                "--", color="#64748b", lw=1.35, zorder=1)

        if panel < 2:
            # HELIOS E->P (2-branch unified curve)
            ax.plot([p[xkey] for p in p_k1_2b], [p[ykey] for p in p_k1_2b],
                    color=FINAL_GRN, lw=3.1, marker="o",
                    markersize=5.2, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
            # HELIOS-E curve
            ax.plot([p[xkey] for p in e_curve], [p[ykey] for p in e_curve],
                    color=TEAL, lw=2.8, marker="D",
                    markersize=5.0, markeredgecolor="white", markeredgewidth=0.6, zorder=4)

            best_idx = frontier_indices([(p[xkey], p[ykey]) for p in ours_all_2d])
            best_front = [ours_all_2d[i] for i in best_idx]
            ax.plot([p[xkey] for p in best_front], [p[ykey] for p in best_front],
                    color=env_col, lw=1.45, linestyle=(0, (4, 3)), zorder=5)

            for xv in (0.52, 0.78):
                ax.axvline(xv, color="#94a3b8", lw=0.85, ls=(0, (3, 3)), alpha=0.65, zorder=1)
            for rx, rlabel in ((0.307, "Redraw"), (0.650, "Balanced"), (0.917, "High content")):
                ax.annotate(rlabel, xy=(rx, 0.895), xycoords=("data", "axes fraction"),
                            ha="center", va="center", fontsize=9.4, fontweight="bold", color="#334155",
                            bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", lw=0.7), zorder=2)

            if panel == 0:
                ax.axhline(0.4116, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
                ax.text(.127, .417, "Identity 0.412", fontsize=9.1, color=CRIMSON)
                ax.scatter(anchor_c, new_2b_ds, marker="D", s=48, color=FINAL_GRN,
                           edgecolors="white", linewidths=.65, zorder=7)
                _label(ax, f"HELIOS {new_2b_ds:.4f}", anchor_c, new_2b_ds, (29, -2), FINAL_DARK, True)
            else:
                ax.axhline(20.0, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
                ax.text(.23, 15.8, "Identity 20.0%", fontsize=9.1, color=CRIMSON)
                ax.plot([anchor_c, anchor_c], [sg_t1, new_2b_t1], color=FINAL_DARK, lw=1.3, zorder=6)
                ax.scatter(anchor_c, new_2b_t1, marker="D", s=52, color=FINAL_GRN,
                           edgecolors="white", linewidths=.65, zorder=7)
                _label(ax, f"HELIOS {new_2b_t1:.1f}%\n(+{new_2b_t1-sg_t1:.1f} pp vs SG)",
                       anchor_c, new_2b_t1, (12, 13), FINAL_DARK, True)

            p = p_k1_2b[-1]
            _label(ax, "s=1.25", p[xkey], p[ykey], [(-7, 4), (8, 7)][panel], FINAL_DARK, True)
            if panel == 0:
                for point, off in [(e_curve[0], (0, 23)), (e_curve[-1], (-14, -10))]:
                    _label(ax, f"E λ={point['strength']}", point[xkey], point[ykey], off, TEAL_DARK, True)
        else:
            # Panel (c): measured reference throughput vs. reported external speeds.
            for p, marker, col, off in zip(
                c_points,
                ["D", "o"],
                [TEAL, FINAL_GRN],
                [(-12, -7), (-9, 9)],
            ):
                ax.scatter(p[xkey], p[ykey], s=60 if marker == "o" else 46, marker=marker,
                           c=col, edgecolors="white", linewidths=0.7, zorder=6)
                _label(ax, f"{p['label']}\n({p[ykey]:.4f})", p[xkey], p[ykey], off, col, True)
            c_front_idx = frontier_indices([(p[xkey], p[ykey]) for p in c_points])
            c_front = [c_points[i] for i in c_front_idx]
            ax.plot([p[xkey] for p in c_front], [p[ykey] for p in c_front],
                    color=env_col, lw=1.45, linestyle=(0, (4, 3)), zorder=5)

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
            _label(ax, lbl, p[xkey], p[ykey], offsets[p["name"]][panel], col,
                   p["name"] in ("StyleGallery", "Hist2Style", "StyleShot"))

        ax.text(0.025, 0.985, title, transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="top", color=INK)
        ax.set_xlabel(xlabel, fontsize=10.2, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.2, fontweight="bold")
        ax.tick_params(labelsize=9.4)
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        if panel == 2:
            ax.axhline(0.0804, color=CRIMSON, lw=1.05, ls=(0, (5, 3)), alpha=0.78, zorder=2)
            ax.annotate("Identity 0.080", xy=(0.02, 0.0804), xycoords=("axes fraction", "data"),
                        xytext=(4, 4), textcoords="offset points", ha="left", fontsize=9.0, color=CRIMSON)
            ax.set_xscale("log")
            all_x = [p[xkey] for p in avail] + [p[xkey] for p in c_points]
            all_y = [p[ykey] for p in avail] + [p[ykey] for p in c_points] + [0.0804]
            ax.set_xlim(*_auto_bounds(all_x, log=True, pad_lo=0.07, pad_hi=0.10))
            ax.set_ylim(*_auto_bounds(all_y, log=False, pad_lo=0.08, pad_hi=0.25))
        else:
            all_x = [p[xkey] for p in avail] + [p[xkey] for p in ours_all_2d]
            all_y = [p[ykey] for p in avail] + [p[ykey] for p in ours_all_2d] + ([0.4116] if panel == 0 else [20.0])
            ax.set_xlim(*_auto_bounds(all_x, log=False, pad_lo=0.05, pad_hi=0.06))
            ax.set_ylim(*_auto_bounds(all_y, log=False, pad_lo=0.11, pad_hi=0.25))

    handles = [
        Line2D([], [], color=FINAL_GRN, marker="o", lw=3.1, label="HELIOS E→P (2B)"),
        Line2D([], [], color=TEAL, marker="D", lw=2.8, label="HELIOS-E (1-NFE)"),
        Line2D([], [], color="#64748b", ls="--", lw=1.35, label="Baseline frontier"),
    ]
    axes[0].legend(handles=handles, ncol=1, loc="lower left", bbox_to_anchor=(0.28, 0.01),
                   frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0",
                   fontsize=9.2, handlelength=1.6)
    fig.subplots_adjust(left=0.052, right=0.99, top=0.96, bottom=0.16, wspace=0.25)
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
