"""Filter and export clean 512x512 natural landscape photos from nature-dataset parquets."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pyarrow.parquet as pq

from src.shanshui import resolve_repo_path

_POS_KEYWORDS = (
    "mountain", "peak", "lake", "river", "valley", "canyon", "gorge",
    "waterfall", "pond", "stream", "cliff", "hill", "mist", "fog",
)
_NEG_KEYWORDS = (
    "man ", "woman", "person", "people", "girl", "boy", "hiker", "climber", "skier",
    "sun", "sunset", "sunrise", "moon", "night", "desert", "cactus", "joshua", "sand ",
    "dune", "car ", "road", "highway", "street", "house", "cabin", "building", "bridge",
    "fence", "sign", "tent", "camp", "boat", "ship", "train", "airplane", "close up",
    "close-up", "flower", "mushroom", "leaf", "leaves", "bark", "wood", "animal",
    "deer", "bear", "bird", "dog", "horse", "sheep", "cow", "fish", "insect",
    "beach", "ocean", "sea ", "surf", "wave", "snowboard", "ski", "city", "town",
    "village", "statue", "pile of", "rock formation",
)


def _caption_ok(caption: str) -> bool:
    s = f" {(caption or '').lower()} "
    return any(k in s for k in _POS_KEYWORDS) and not any(k in s for k in _NEG_KEYWORDS)


def _inspect_pixels(rgb: Image.Image, *, max_sat: float, min_y: float, max_y: float) -> tuple[bool, str]:
    arr = np.asarray(rgb.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    sat_map = arr.max(axis=2) - arr.min(axis=2)
    mean_sat = float(sat_map.mean())
    p95_sat = float(np.percentile(sat_map, 95))
    y_map = arr.mean(axis=2)
    mean_y = float(y_map.mean())
    std_y = float(y_map.std())
    p99_y = float(np.percentile(y_map, 99))

    if mean_sat > max_sat or p95_sat > 0.42:
        return False, "high_sat"
    if mean_y < min_y or mean_y > max_y or std_y < 0.08 or p99_y > 0.992:
        return False, "tone_range"

    # Reject inverted sky-at-bottom images
    top_y, bot_y = float(y_map[:20].mean()), float(y_map[44:].mean())
    top_blue = float((arr[:20, :, 2] - arr[:20, :, 0]).mean())
    bot_blue = float((arr[44:, :, 2] - arr[44:, :, 0]).mean())
    if (bot_y - top_y) > 0.12 and (bot_blue - top_blue) > 0.06:
        return False, "inverted"
    return True, "ok"


def _save_contact_sheet(items: list[tuple[Path, str]], out_path: Path, n_tiles: int = 36) -> None:
    if not items:
        return
    rng = random.Random(2026)
    samp = rng.sample(items, min(n_tiles, len(items)))
    cols, cw, ch = 6, 180, 140
    rows = (len(samp) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cw, rows * ch), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (fp, cap) in enumerate(samp):
        r, c = divmod(idx, cols)
        with Image.open(fp) as im:
            canvas.paste(im.convert("RGB").resize((cw, ch), Image.Resampling.BICUBIC), (c * cw, r * ch))
        draw.rectangle([c * cw, r * ch, c * cw + 170, r * ch + 18], fill=(0, 0, 0))
        draw.text((c * cw + 4, r * ch + 3), cap[:26], fill=(255, 230, 120))
    canvas.save(out_path, quality=90)


def export_clean_nature(
    *,
    parquet_dir: Path,
    output_dir: Path,
    max_count: int = 10000,
    max_sat: float = 0.21,
    min_y: float = 0.26,
    max_y: float = 0.78,
) -> dict[str, Any]:
    """Filter all parquet shards cleanly and export unique 512x512 landscape PNGs/JPEGs."""
    pfiles = sorted(parquet_dir.glob("*.parquet"))
    if not pfiles:
        raise FileNotFoundError(f"No parquet files found in {parquet_dir}")

    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    seen_md5: set[str] = set()
    counts = {"total": 0, "caption_drop": 0, "small_drop": 0, "dup_drop": 0, "high_sat": 0, "tone_range": 0, "inverted": 0, "kept": 0}
    exported: list[tuple[Path, str]] = []
    manifest_rows: list[dict[str, str]] = []

    for shard_idx, pf_path in enumerate(pfiles):
        tbl = pq.read_table(pf_path, columns=["image", "caption"])
        n = len(tbl)
        imgs_col = tbl["image"]
        caps_col = tbl["caption"]
        for i in range(n):
            counts["total"] += 1
            cap = str(caps_col[i].as_py() or "")
            if not _caption_ok(cap):
                counts["caption_drop"] += 1
                continue
            cell = imgs_col[i].as_py()
            raw = cell["bytes"] if isinstance(cell, dict) else cell
            digest = hashlib.md5(raw).hexdigest()
            if digest in seen_md5:
                counts["dup_drop"] += 1
                continue
            with Image.open(io.BytesIO(raw)) as im:
                w, h = im.size
                if min(w, h) < 384:
                    counts["small_drop"] += 1
                    continue
                rgb = im.convert("RGB")
                ok, reason = _inspect_pixels(rgb, max_sat=max_sat, min_y=min_y, max_y=max_y)
                if not ok:
                    counts[reason] += 1
                    continue
                seen_md5.add(digest)
                out_p = img_dir / f"nat_{counts['kept']:05d}_{digest[:8]}.jpg"
                if rgb.size != (512, 512):
                    rgb = rgb.resize((512, 512), Image.Resampling.BICUBIC)
                rgb.save(out_p, quality=94)
            counts["kept"] += 1
            exported.append((out_p, cap))
            manifest_rows.append({"file": out_p.name, "caption": cap})
            if max_count > 0 and counts["kept"] >= max_count:
                break
        print(f"[NatureFilter] Shard {shard_idx + 1}/{len(pfiles)}: kept={counts['kept']}/{counts['total']}", flush=True)
        if max_count > 0 and counts["kept"] >= max_count:
            break

    _save_contact_sheet(exported, output_dir / "nature_clean_audit.jpg", n_tiles=36)
    (output_dir / "index.json").write_text(json.dumps({"counts": counts, "rows": manifest_rows}, indent=2), encoding="utf-8")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet-dir", default="datasets/nature-dataset/data")
    ap.add_argument("--output-dir", default="datasets/shanshui_nature_clean")
    ap.add_argument("--max-count", type=int, default=10000)
    ap.add_argument("--max-sat", type=float, default=0.21)
    args = ap.parse_args()
    stats = export_clean_nature(
        parquet_dir=resolve_repo_path(args.parquet_dir),
        output_dir=resolve_repo_path(args.output_dir),
        max_count=args.max_count,
        max_sat=args.max_sat,
    )
    print("[NatureFilter] Done:", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
