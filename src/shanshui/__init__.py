"""V35 SWD-off Shan-shui (Chinese landscape painting) training & evaluation package."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

REPO = Path(__file__).resolve().parents[2]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SHOWCASE_PHOTOS = (
    "guilin1.jpg",
    "huangshan1.jpg",
    "jiangnan1.jpg",
    "alps1.jpg",
    "changjiang1.jpg",
    "beiyue1.jpg",
)

HELD_OUT_ART_REFS = frozenset({
    "fuchun3_1.jpg", "shuimo1.jpg", "claborate1.jpg", "xishan.jpg",
    "fuchun.jpg", "shanshui2.jpg", "wuguanzhong_3.jpg", "ink_and_wash.jpg",
    "44296041_1.jpg", "44296041_10.jpg", "640.jpeg", "Chinese_style_4.jpeg",
    "fuchun4_5.jpg", "shanshui11.jpeg", "shuimo2.jpg", "shuimo10.jpg",
    "sumiao1.jpg", "xishan3_1.jpg", "xishan_linmo1.jpg", "claborate3.jpg",
})


def load_rgb512(path: Path, *, crop_extreme_ar: bool = False) -> torch.Tensor:
    """Load an image as 512x512 RGB float32 tensor in [0, 1], cropping extreme aspect scrolls proportionally."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        ar = max(w / max(1, h), h / max(1, w))
        if crop_extreme_ar and ar > 1.45:
            out = ImageOps.fit(rgb, (512, 512), method=Image.Resampling.BICUBIC)
        else:
            out = rgb.resize((512, 512), Image.Resampling.BICUBIC)
        arr = np.asarray(out, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def is_valid_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMG_EXTS and not path.name.startswith("._")


def make_comparison_grid(
    rows_imgs: list[list[np.ndarray]],
    col_titles: list[str],
    row_titles: list[str],
    *,
    cell: int = 224,
) -> Image.Image:
    """Render a labeled RGB uint8 comparison grid."""
    n_r, n_c = len(rows_imgs), len(rows_imgs[0])
    top_h, left_w = 28, 130
    canvas = Image.new("RGB", (left_w + n_c * cell, top_h + n_r * cell), (245, 244, 240))
    draw = ImageDraw.Draw(canvas)
    for c, title in enumerate(col_titles):
        draw.text((left_w + c * cell + 8, 6), title, fill=(20, 20, 20))
    for r, rtitle in enumerate(row_titles):
        draw.text((6, top_h + r * cell + cell // 2 - 8), rtitle[:18], fill=(20, 20, 20))
        for c, arr in enumerate(rows_imgs[r]):
            canvas.paste(
                Image.fromarray(arr).resize((cell, cell), Image.Resampling.BICUBIC),
                (left_w + c * cell, top_h + r * cell),
            )
    return canvas


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO / p)


def collect_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if is_valid_image(p))
