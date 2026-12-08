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
    ("(b) Specialize transport", "Matched DINO-C $=0.50$",
     ("Shared\n58.04M", "Specialized\nE+P"), (61.06, 83.85)),
    ("(c) Remove decoder prior", "Same latents, $s=1.00$",
     ("Full\nSD-VAE", "WikiArt\ntuned", "Pruned\nS10B"), (64.00, 68.67, 75.07)),
)


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.65), facecolor="white")
    for ax, (title, protocol, labels, values) in zip(axes, PANELS):
        colors = ["#94a3b8"] * (len(values) - 1) + ["#07836d"]
        bars = ax.bar(range(len(values)), values, color=colors, width=.62)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1.6, f"{value:.2f}%",
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", pad=13)
        ax.text(0, 1.01, protocol, transform=ax.transAxes, fontsize=10, color="#475569")
        ax.set_xticks(range(len(values)), labels, fontsize=10.5)
        ax.set_ylim(0, 100)
        ax.set_ylabel("All750 CSD Top-1 (%)", fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=1.7)
    OUT.mkdir(exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"fig4_mechanism_contrasts.{extension}", dpi=250 if extension == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
