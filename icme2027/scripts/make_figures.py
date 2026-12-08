#!/usr/bin/env python3
"""Generate Fig. 2 (Four-Group Mechanistic Evidence) for the updated CLEAVE manuscript.
Note: Main Pareto triptychs (Cross600 & All750) are consumed directly from
docs/performance/protocol_comparison/figures/{cross600,all750}_triptych.png.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ICME_DIR = Path(__file__).resolve().parent
FIG_DIR = ICME_DIR / "figures"

INK = "#0f172a"
TEAL = "#0d9488"
TEAL_DARK = "#115e59"
FINAL_GRN = "#059669"
FINAL_DARK = "#064e3b"
AMBER = "#d97706"
CRIMSON = "#be123c"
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
    ax.text(3.0, 44.0, "20% Chance\n(+4.8/+6.7pp\nvs Whiten)", ha="center", va="bottom",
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
    plot_fig2_mechanistic_evidence()
