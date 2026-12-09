#!/usr/bin/env python3
"""Render three verified All750 mechanism contrasts from Table II."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["pdf.fonttype"] = 42


OUT = Path(__file__).resolve().parents[1] / "figures"
PANELS = (
    ("(a) Escape source-lock", "Fixed P, $s=1.00$",
     ("Source\nchroma", "E draft", "E+A3"), (31.73, 72.00, 74.13)),
    ("(b) Hybrid E+P", "Matched $C=0.50$",
     ("Shared\n58.0M", "Hybrid\nE+P"), (61.06, 83.85)),
    ("(c) Prune decoder", "Same latents, $s=1.00$",
     ("Full\nVAE", "WikiArt\nFT", "Pruned\nS10B"), (64.00, 68.67, 75.07)),
)


def main() -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(6.8, 2.2), sharey=True, facecolor="white",
        gridspec_kw={"width_ratios": [3, 2, 3], "wspace": 0.22},
    )
    for idx, (ax, (title, protocol, labels, values)) in enumerate(zip(axes, PANELS)):
        colors = ["#94a3b8"] * (len(values) - 1) + ["#07836d"]
        bars = ax.bar(range(len(values)), values, color=colors, width=0.60)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.8, f"{value:.2f}%",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=9.6, fontweight="bold", pad=12)
        ax.text(0, 1.02, protocol, transform=ax.transAxes, fontsize=8.0, color="#475569")
        ax.set_xticks(range(len(values)), labels, fontsize=8.2)
        ax.set_ylim(0, 102)
        if idx == 0:
            ax.set_ylabel("All750 CSD Top-1 (%)", fontsize=8.6)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    OUT.mkdir(exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig4_mechanism_contrasts.{extension}",
                    dpi=250 if extension == "png" else None,
                    bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    main()
