#!/usr/bin/env python3
"""Build Qualitative Comparison & Boundary Figure (fig5_qualitative) using real V35 Final
and V36/F2 images from docs/icme2027/fig_final_picks/.

Zone (a): Final Closed-Set Regime & Knob Sweep (idx=34 Madonna -> Ukiyo-e) showing E-Core
          standalone path vs discrete E->A3->P regime jump and progressive redraw.
Zone (b): 3x8 Cross-Movement Comparison & Failure/Boundary Cases (from F2 VLM eval):
          Row 1 (idx=596 Rococo -> Impressionism): Closed-set success vs One-shot noise
          Row 2 (idx=004 Early Ren. -> Ukiyo-e): Hard-style failure at moderate s=0.85
          Row 3 (idx=268 Impressionism -> Rococo): One-shot t50 content-damage boundary
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICME_DIR = Path(__file__).resolve().parent
REPO = ICME_DIR.parents[1]
PICKS = ICME_DIR / "fig_final_picks"
FIG_DIR = ICME_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def _load(path: Path, size: int = 320) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def build_qualitative_grid():
    fig = plt.figure(figsize=(14.4, 7.6), facecolor="white")

    # =========================================================================
    # ZONE (a): Top 7-Column Real V35 Final Sweep (idx=34 Madonna -> Ukiyo-e)
    # =========================================================================
    src_a = _load(REPO / "data/test/Early_Renaissance/Early_Renaissance__benozzo-gozzoli_madonna-and-child-1485.jpg")
    sweep_items = [
        ("Source $x_s$", "Early Ren. (Identity)", src_a, "#1e3a8a", 1.3),
        ("E-Core $\\lambda=0.40$", "Standalone (.856 C)", _load(PICKS / "0034__e_l040.png"), "#0d9488", 1.9),
        ("E-Core $\\lambda=0.75$", "Standalone (.720 C)", _load(PICKS / "0034__e_l075.png"), "#0d9488", 1.9),
        ("P-Core $s=0.85$", "E→A3→P (.651 C)", _load(PICKS / "0034__p_s085.png"), "#059669", 2.0),
        ("P-Core $s=1.00$", "Redraw (.550 C)", _load(PICKS / "0034__p_s100.png"), "#059669", 2.0),
        ("P-Core $s=1.25$", "Strong (.468 C)", _load(PICKS / "0034__p_s125.png"), "#059669", 2.0),
        ("P-Core $s=1.50$", "Max (.344 C, 91.2%)", _load(PICKS / "0034__p_s150.png"), "#059669", 2.0),
    ]

    gs_top = fig.add_gridspec(1, 7, left=0.055, right=0.992, top=0.895, bottom=0.642, wspace=0.05)
    for idx, (t_main, t_sub, arr, ec, lw) in enumerate(sweep_items):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(arr)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(ec); sp.set_linewidth(lw)
        ax.set_title(t_main, fontsize=8.8, weight="bold", color=ec, pad=11)
        ax.text(0.5, 1.015, t_sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.2, color="#334155", weight="bold")
        if idx == 0:
            ax.text(-0.14, 0.5, "(a) Final Model\nKnob Sweep", transform=ax.transAxes, ha="right", va="center",
                    fontsize=8.6, weight="bold", color="#0f172a", rotation=90)

    fig.text(0.265, 0.968, "Standalone E-Core (11.13M, 1-NFE, 0 P calls)", ha="center", va="center",
             fontsize=8.0, weight="bold", color="#0f766e",
             bbox=dict(boxstyle="round,pad=0.2", fc="#f0fdfa", ec="#0d9488", lw=1.0))
    fig.text(0.715, 0.968, "E→A3→P Redraw Path (44.54M P · Discrete Regime Jump RMSE=0.194 at Boundary)", ha="center", va="center",
             fontsize=8.0, weight="bold", color="#064e3b",
             bbox=dict(boxstyle="round,pad=0.2", fc="#ecfdf5", ec="#059669", lw=1.0))

    # =========================================================================
    # ZONE (b): 3x8 Cross-Movement Comparison & Failure / Boundary Cases
    # =========================================================================
    rows_spec = [
        ("0596", "Success Case:\nRococo → Imp.",
         REPO / "docs/performance/images/baselines_D5_512/jpg/seedream/Rococo_Rococo__william-hogarth_the-countess-s-morning-levee_to_Impressionism.jpg"),
        ("0004", "Hard Style (Ukiyo):\nEarly Ren. → Uki.",
         REPO / "docs/performance/images/baselines_D5_512/jpg/seedream/Early_Renaissance_Early_Renaissance__andrea-mantegna_adoration-of-the-magi-central-panel-from-the-altarpiece_to_Ukiyo_e.jpg"),
        ("0268", "One-Shot Damage:\nImp. → Rococo",
         REPO / "docs/performance/images/baselines_D5_512/jpg/seedream/Impressionism_Impressionism__nikolay-bogdanov-belsky_connoisseurs-of-books-knowledge-is-power_to_Rococo.jpg"),
    ]
    cols_spec = [
        ("Source", "source", "Input $x_s$", "#1e293b", False),
        ("Reference", "ref", "Class Ref / One-Shot In", "#92400e", False),
        ("StyleGallery", "stylegallery", "30.4 s · Open-Ref", "#6d28d9", False),
        ("Seedream 4.5", "seedream", "20.0 s · Commercial", "#475569", False),
        ("CLEAVE-One", "one_t50", "Open-Ref (τ=0.50)", "#b45309", True),
        ("CLEAVE E-Core", "e_l075", "Standalone (λ=0.75)", "#0f766e", True),
        ("CLEAVE P (s=0.85)", "p_s085", "Closed-Set (C=.651)", "#064e3b", True),
        ("CLEAVE P (s=1.00)", "p_s100", "Closed-Set (69.7%)", "#064e3b", True),
    ]

    gs_bot = fig.add_gridspec(3, 8, left=0.055, right=0.992, top=0.562, bottom=0.015, wspace=0.042, hspace=0.055)
    for r_i, (idx_str, row_lbl, seedream_p) in enumerate(rows_spec):
        for c_i, (col_title, key, sub_lbl, col_hex, is_ours) in enumerate(cols_spec):
            ax = fig.add_subplot(gs_bot[r_i, c_i])
            img_p = seedream_p if key == "seedream" else (PICKS / f"{idx_str}__{key}.png")
            ax.imshow(_load(img_p, 320))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(col_hex if is_ours or key == "stylegallery" else "#334155")
                sp.set_linewidth(1.8 if is_ours else 0.9)
            if r_i == 0:
                ax.set_title(f"{col_title}\n", fontsize=8.3, weight="bold", color=col_hex, pad=2)
                ax.text(0.5, 1.02, sub_lbl, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6.8, color=col_hex if is_ours else "#475569", weight="bold" if is_ours else "normal")
            if c_i == 0:
                ax.text(-0.13, 0.5, row_lbl, transform=ax.transAxes, ha="right", va="center",
                        fontsize=8.0, weight="bold", color="#0f172a", rotation=90)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"fig5_qualitative.{ext}", dpi=260 if ext == "png" else None)
    plt.close(fig)
    print("[Qual] Saved fig5_qualitative.{pdf,png,svg}")


if __name__ == "__main__":
    build_qualitative_grid()
