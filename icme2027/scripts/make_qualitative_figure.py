#!/usr/bin/env python3
"""Build the compact ICME qualitative strength/baseline comparison figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ICME_DIR = Path(__file__).resolve().parents[1]
PICKS = ICME_DIR / "fig_final_picks_v2"
FIG_DIR = ICME_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


def load(path: Path, size: int = 300) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def tile(axis, path: Path, title: str, subtitle: str, color: str, ours: bool) -> None:
    axis.imshow(load(path))
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(color)
        spine.set_linewidth(1.6 if ours else 0.8)
    axis.set_title(title, fontsize=8.0, fontweight="bold", color=color, pad=8)
    axis.text(0.5, 1.01, subtitle, transform=axis.transAxes, ha="center", va="bottom",
              fontsize=6.2, color=color if ours else "#475569")


def build() -> None:
    fig = plt.figure(figsize=(14.4, 3.55), facecolor="white")
    top = fig.add_gridspec(1, 4, left=0.045, right=0.995, top=0.86, bottom=0.57, wspace=0.035)
    sweep = [
        ("Source", "Early Ren. input", "0034__source.png", "#1e3a8a", False),
        ("E λ=.75", "1-NFE", "0034__e_l075.png", "#0d9488", True),
        ("P s=.85", "balanced", "0034__p_s085.png", "#059669", True),
        ("P s=1.50", "strong redraw", "0034__p_s150.png", "#064e3b", True),
    ]
    for column, (title, subtitle, filename, color, ours) in enumerate(sweep):
        tile(fig.add_subplot(top[0, column]), PICKS / filename, title, subtitle, color, ours)
    fig.text(0.52, 0.955, "(a) Dual-core strength sweep: 0034 Early Renaissance → Ukiyo-e",
             ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")

    bottom = fig.add_gridspec(2, 6, left=0.045, right=0.995, top=0.47, bottom=0.035,
                              wspace=0.035, hspace=0.10)
    rows = [
        ("0461", "Rococo → Impressionism", "p_s100"),
        ("0277", "Impressionism → Minimalism", "p_s150"),
    ]
    columns = [
        ("Source", "input", "source", "#1e293b", False),
        ("StyleShot", "24.5 s", "styleshot", "#64748b", False),
        ("StyleGallery", "30.4 s", "stylegallery", "#6d28d9", False),
        ("CLEAVE E", "λ=.75 · 1-NFE", "e_l075", "#0f766e", True),
        ("CLEAVE P", "s=.85", "p_s085", "#059669", True),
        ("CLEAVE P", "strong", "p_strong", "#064e3b", True),
    ]
    for row, (task, label, strong_key) in enumerate(rows):
        for column, (title, subtitle, key, color, ours) in enumerate(columns):
            actual = strong_key if key == "p_strong" else key
            axis = fig.add_subplot(bottom[row, column])
            tile(axis, PICKS / f"{task}__{actual}.png", title, subtitle, color, ours)
            if column == 0:
                axis.set_ylabel(label, fontsize=7.0, fontweight="bold", color="#0f172a", labelpad=4)
    fig.text(0.52, 0.515, "(b) Zero-reference CLEAVE (30–70 ms) vs. online-reference diffusion (20–30 s)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        fig.savefig(FIG_DIR / f"fig5_qualitative.{extension}",
                    dpi=300 if extension == "png" else None, facecolor="white")
    plt.close(fig)
    print("[Qual] Saved compact fig5_qualitative.{pdf,png,svg}")


if __name__ == "__main__":
    build()
