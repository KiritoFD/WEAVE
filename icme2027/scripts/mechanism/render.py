"""Render the aligned source-lock, transport, and same-latent decoder images."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "icme2027/figures/mechanism_task009"
OUT = ROOT / "icme2027/figures"
plt.rcParams["pdf.fonttype"] = 42

TILES = (
    (("Source", "source"), ("Source chroma", "source_chroma"), ("E draft", "e_draft"), ("E draft + A3", "e_a3")),
    (("Target exemplar", "target_reference"), ("Source", "source"), ("Unified flow", "shared_flow"), ("Specialized E+P", "specialized_flow")),
    (("Full SD-VAE", "full_decoder"), ("Pruned S10B", "pruned_decoder"), ("Full detail (2x)", "full_decoder"), ("S10B detail (2x)", "pruned_decoder")),
)
CROP = (80, 45, 336, 301)


def main() -> None:
    fig, axes = plt.subplots(3, 4, figsize=(10.4, 8.3), facecolor="white")
    for row, tiles in enumerate(TILES):
        for col, (label, name) in enumerate(tiles):
            ax = axes[row, col]
            highlighted = (row, col) in {(0, 3), (1, 3), (2, 1), (2, 3)}
            image = Image.open(ASSETS / f"{name}.png").convert("RGB")
            if row == 2 and col >= 2:
                image = image.crop(CROP)
            ax.imshow(image, interpolation="nearest")
            ax.set_title(label, fontsize=12, pad=5, color="#006c60" if highlighted or (row, col) == (0, 2) else "#273449")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(2 if highlighted else .7)
                spine.set_edgecolor("#008b75" if highlighted else "#bcc5d0")
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.97, wspace=.06, hspace=.27)
    for row, label in enumerate(("(a) Escape source-lock", "(b) Specialize transport", "(c) Decoder is not neutral")):
        pos = axes[row, 0].get_position()
        fig.text(pos.x0, pos.y1 + .035, label, fontsize=12, fontweight="bold", color="#152c43")
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"fig_s2_mechanism_visual.{extension}", dpi=220 if extension == "png" else None, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
