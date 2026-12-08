#!/usr/bin/env python3
"""Render the three-filter CLEAVE architecture overview."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["pdf.fonttype"] = 42


OUT = Path(__file__).resolve().parents[1] / "figures"
STAGES = (
    ("I  CONDITIONING", "Stiefel polar quotient", "Gram probe 91.3% → 20.7%", "Offline style bank", "#dff7f4", "#087e79"),
    ("II  TRANSPORT", "E  or  E → A3 → P", "Escape source-locked starts", "High-content / strong redraw", "#e8f0ff", "#2859a1"),
    ("III  DECODING", "Pruned S10B", "49.49M → 10.66M", "+11.07 pp, same latents", "#fff0e5", "#b65d17"),
)


def main() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 2.4), facecolor="white")
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    for i, (label, title, metric, detail, fill, edge) in enumerate(STAGES):
        x = 0.05 + i * 3.45
        ax.add_patch(FancyBboxPatch((x, .12), 3.1, 2.15, boxstyle="round,pad=0.08,rounding_size=.12",
                                     facecolor=fill, edgecolor=edge, linewidth=1.7))
        ax.text(x + .18, 1.98, label, color=edge, fontsize=11, fontweight="bold", va="center")
        ax.text(x + .18, 1.45, title, color="#152239", fontsize=13.5, fontweight="bold", va="center")
        ax.text(x + .18, .90, metric, color="#152239", fontsize=11, va="center")
        ax.text(x + .18, .42, detail, color="#394b65", fontsize=10.5, va="center")
        if i < 2:
            ax.add_patch(FancyArrowPatch((x + 3.18, 1.2), (x + 3.39, 1.2),
                                         arrowstyle="-|>", mutation_scale=17, linewidth=1.6,
                                         color="#475569"))
    OUT.mkdir(exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig2_cleave_filters.{extension}", dpi=250 if extension == "png" else None,
                    bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


if __name__ == "__main__":
    main()
