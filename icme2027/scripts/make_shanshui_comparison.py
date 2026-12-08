#!/usr/bin/env python3
"""Render matched Shan-shui examples with the shared reference inset."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["pdf.fonttype"] = 42

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT.parent / "runs/shanshui_baselines/preset_selection10"
OUT = ROOT / "figures"
ROWS = (
    ("huangshan6__ink_wash", "Ink Wash · Huangshan"),
    ("changjiang6__light_crimson", "Light Crimson · Gorge"),
    ("beiyue9__blue_green", "Blue-Green · Foliage"),
)
COLS = ("Photo + Ref", "StyTr²", "AesPA-Net", "StyleGallery", "CLEAVE")


def main() -> None:
    records = {r["task_id"]: r for r in json.loads((INPUT / "showcase.json").read_text())}
    fig, axes = plt.subplots(3, 5, figsize=(14, 8.2), facecolor="white",
                             gridspec_kw={"left": .085, "right": .995, "top": .92,
                                          "bottom": .015, "wspace": .018, "hspace": .025})
    for row, (task_id, label) in enumerate(ROWS):
        record = records[task_id]
        photo = Image.open(INPUT / record["source_path"]).convert("RGB")
        ref = Image.open(INPUT / record["style_paths"]).convert("RGB")
        assert photo.size == ref.size == (512, 512)
        inset = ref.resize((136, 136), Image.Resampling.LANCZOS)
        photo.paste(inset, (370, 370))
        paths = [None] + [INPUT / "outputs" / method / record["output"]
                          for method in ("StyTr2", "AesPA", "StyleGallery", "CLEAVE")]
        for col, path in enumerate(paths):
            ax = axes[row, col]
            ax.imshow(photo if path is None else Image.open(path).convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(2.4 if col == 4 else .6)
                spine.set_edgecolor("#047857" if col == 4 else "#94a3b8")
            if row == 0:
                ax.set_title(COLS[col], fontsize=14, fontweight="bold", pad=6,
                             color="#047857" if col == 4 else "#1e293b")
            if col == 0:
                ax.set_ylabel(label, fontsize=11, fontweight="bold", labelpad=5)
                ax.text(.74, .27, "Ref", transform=ax.transAxes, ha="left", va="top",
                        fontsize=11, color="white", fontweight="bold",
                        bbox={"facecolor": "#0f172a", "pad": 2})
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"fig4_shanshui_comparison.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
