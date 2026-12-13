#!/usr/bin/env python3
"""Render paired WikiArt source, target exemplar, and stylized outputs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["pdf.fonttype"] = 42

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
PICKS = ROOT / "fig_final_picks_v2"
OUT = ROOT / "figures"
MANIFEST = REPO / "docs/baseline/StyleGallery/sg750_manifest.csv"


def tile(ax, path: Path, *, ours: bool = False) -> None:
    ax.imshow(Image.open(path).convert("RGB"))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(2.3 if ours else 0.6)
        spine.set_edgecolor("#047857" if ours else "#94a3b8")


def main() -> None:
    rows = (
        ("0461", "Rococo → Imp."),
        ("0034", "Early Ren. → Uki"),
    )
    cols = (
        ("Source", "source", False),
        ("Target Ref", "ref", False),
        ("Seedream\n20 s", "seedream", False),
        ("StyleShot\n24.5 s", "styleshot", False),
        ("StyleGallery\n30.4 s", "stylegallery", False),
        ("Qwen-Img-2.1T\n16.1 s", "qwen", False),
        ("StyleID\n5.04 s", "styleid", False),
        ("HELIOS E\n160 ms", "e_l075", True),
        ("HELIOS P (2B)\n253 ms", "k1_2b_s090", True),
    )
    qwen = {
        "0461": REPO / "docs/baseline/QwenImage21Turbo/images/Rococo__Rococo__antoine-watteau_the-delicate-musician__Impressionism.png",
        "0034": REPO / "docs/baseline/QwenImage21Turbo/images/Early_Renaissance__Early_Renaissance__benozzo-gozzoli_madonna-and-child-1485__Ukiyo_e.png",
    }
    with MANIFEST.open(encoding="utf-8-sig", newline="") as manifest:
        refs = list(csv.DictReader(manifest))
    fig = plt.figure(figsize=(14, 4.1), facecolor="white")
    top = fig.add_gridspec(2, 9, left=.082, right=.995, bottom=.02, top=.91,
                           wspace=.018, hspace=.035)
    for r, (task, label) in enumerate(rows):
        for c, (heading, key, ours) in enumerate(cols):
            ax = fig.add_subplot(top[r, c])
            folder = PICKS / "p11_20261213" if ours else PICKS
            path = folder / f"{task}__{key}.png"
            if key == "ref":
                ref = refs[int(task)]
                path = REPO / "datasets/distinct5_512/train" / ref["target_style"] / Path(ref["style_paths"]).name
            elif key == "qwen":
                path = qwen[task]
            tile(ax, path, ours=ours)
            if r == 0:
                ax.set_title(heading, fontsize=11.5 if key == "qwen" else 13, fontweight="bold", pad=6,
                             color="#047857" if ours else "#1e293b")
            if c == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold", labelpad=5)
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"fig5_qualitative.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    main()
