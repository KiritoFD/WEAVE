#!/usr/bin/env python3
"""Build crisp Shan-shui 3-substyle domain-generalization figures for ICME 2027 & presentations.

Outputs:
  - figures/fig6_shanshui_generalization.{pdf,png,svg}: Compact single-column 2x4 grid for ICME paper
  - figures/fig6_shanshui_wide.{png,svg}: Wide 3x4 showcase for Chinese paper & PPT
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ICME_DIR = Path(__file__).resolve().parents[1]
PICKS = ICME_DIR / "fig_final_picks_v2" / "shanshui"
FIG_DIR = ICME_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

COLS = [
    ("photo", "Photo Input", "Unseen Scenic", "#334155", 0.9),
    ("ink_wash", "Ink Wash", "100% CSD", "#0f172a", 1.4),
    ("light_crimson", "Light Crimson", "72.7% CSD", "#b45309", 1.4),
    ("blue_green", "Blue-Green", "98.0% CSD", "#0f766e", 1.4),
]


def _render_grid(scenes: list[tuple[str, str]], figsize: tuple[float, float], out_stem: str, exts: tuple[str, ...]) -> None:
    n_rows = len(scenes)
    n_cols = len(COLS)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=figsize,
        facecolor="white",
        gridspec_kw={"wspace": 0.045, "hspace": 0.065},
    )
    if n_rows == 1:
        axes = [axes]

    title_fs = 7.4 if figsize[0] < 5 else 9.6
    sub_fs = 6.1 if figsize[0] < 5 else 8.0
    row_fs = 6.8 if figsize[0] < 5 else 9.2

    for r, (scene, label) in enumerate(scenes):
        for c, (key, title, sub, col_hex, lw) in enumerate(COLS):
            ax = axes[r][c]
            img = Image.open(PICKS / f"{scene}__{key}.png").convert("RGB")
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(lw)
                sp.set_edgecolor(col_hex)
            if r == 0:
                ax.set_title(title, fontsize=title_fs, pad=10.5 if figsize[0] < 5 else 13.0,
                             fontweight="bold", color=col_hex)
                ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=sub_fs, color="#475569", fontweight="bold")
            if c == 0:
                ax.set_ylabel(label, fontsize=row_fs, labelpad=3.5, fontweight="bold", color="#0f172a")

    if figsize[0] < 5:
        fig.subplots_adjust(left=0.075, right=0.992, top=0.84, bottom=0.015)
    else:
        fig.subplots_adjust(left=0.065, right=0.992, top=0.89, bottom=0.015)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        out = FIG_DIR / f"{out_stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_stem}.{{{','.join(exts)}}}")


def main() -> None:
    _render_grid(
        scenes=[("huangshan6", "Huangshan"), ("changjiang2", "Yangtze Gorge")],
        figsize=(3.48, 2.08),
        out_stem="fig6_shanshui_generalization",
        exts=("pdf", "png", "svg"),
    )
    _render_grid(
        scenes=[("huangshan6", "Mt. Huangshan"), ("changjiang2", "Yangtze Gorge"), ("yandangshan1", "Mt. Yandang")],
        figsize=(8.6, 6.8),
        out_stem="fig6_shanshui_wide",
        exts=("png", "svg"),
    )


if __name__ == "__main__":
    main()
