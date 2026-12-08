"""Lay out ten verified Shan-shui comparisons into two printable panels."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads((args.inputs / "showcase.json").read_text(encoding="utf-8"))
    assert len(rows) == len({row["photo_index"] for row in rows}) == 10
    cell, gap, left, top = 246, 8, 76, 50
    labels = ("原图", "参考图", "CLEAVE", "StyTr²", "AesPA-Net", "StyleGallery")
    methods = ("CLEAVE", "StyTr2", "AesPA", "StyleGallery")
    styles = {"ink_wash": "水墨", "light_crimson": "浅绛", "blue_green": "青绿"}
    heading_font = ImageFont.truetype(str(args.font), 25)
    row_font = ImageFont.truetype(str(args.font), 22)
    args.out.mkdir(parents=True, exist_ok=True)
    for panel in range(2):
        canvas = Image.new("RGB", (left + len(labels) * (cell + gap), top + 5 * (cell + gap)), "#fbfaf7")
        draw = ImageDraw.Draw(canvas)
        for col, label in enumerate(labels):
            draw.text((left + col * (cell + gap) + cell // 2, 24), label, fill="#183443",
                      font=heading_font, anchor="mm")
        for i, row in enumerate(rows[5 * panel:5 * panel + 5]):
            y = top + i * (cell + gap)
            draw.text((left // 2, y + cell // 2), styles[row["target_style"]], fill="#183443",
                      font=row_font, anchor="mm")
            files = [args.inputs / row[k] for k in ("source_path", "style_paths")]
            files += [args.inputs / "outputs" / method / row["output"] for method in methods]
            for col, file in enumerate(files):
                with Image.open(file) as image:
                    assert image.size == (512, 512), file
                    tile = image.convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
                canvas.paste(tile, (left + col * (cell + gap), y))
        canvas.save(args.out / f"shanshui_comparison_{panel + 1}.png", optimize=True)


if __name__ == "__main__":
    main()
