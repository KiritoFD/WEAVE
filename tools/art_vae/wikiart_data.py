"""On-the-fly RGB loader for the full WikiArt S10B training pool.

The official WikiArt JPEGs are read directly from their train/test roots and
resized to 512x512 with PIL BICUBIC, matching `tools/vae_suite/pack_wikiart_512_raw.py`
without materialising the ~75 GB raw memmap again. Sample identity, order and
style labels come from the frozen `wikiart_512_raw_manifest.json` and the
S10B `raw_index_train.npy` / `raw_index_holdout.npy` arrays.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


class WikiArtRGBIndex:
    """Resolve manifest raw indices to RGB files and style ids."""

    def __init__(self, root: Path, manifest_path: str, image_roots: list[str]):
        self.root = Path(root)
        self.manifest_path = _resolve(self.root, manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"WikiArt manifest is missing: {self.manifest_path}")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.records = manifest["records"]
        self.style_to_id = manifest["style_to_id"]
        self.num_styles = int(manifest["num_styles"])
        self.image_roots = [_resolve(self.root, p) for p in image_roots]
        for path in self.image_roots:
            if not path.is_dir():
                raise FileNotFoundError(f"WikiArt image root is missing: {path}")
        self._lookup: dict[str, Path] | None = None

    def _build_lookup(self) -> dict[str, Path]:
        lookup: dict[str, Path] = {}
        for root in self.image_roots:
            for path in root.iterdir():
                if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    if path.name in lookup:
                        raise ValueError(f"duplicate WikiArt filename across roots: {path.name}")
                    lookup[path.name] = path
        if not lookup:
            raise RuntimeError("WikiArt image roots contain no images")
        return lookup

    def resolve_records(self, raw_indices: np.ndarray) -> tuple[list[Path], np.ndarray]:
        if self._lookup is None:
            self._lookup = self._build_lookup()
        raw = np.asarray(raw_indices, dtype=np.int64)
        if raw.ndim != 1 or len(raw) == 0:
            raise ValueError("raw_indices must be a nonempty 1-D array")
        if raw.min() < 0 or raw.max() >= len(self.records):
            raise IndexError("raw_index outside manifest record range")
        paths: list[Path] = []
        styles = np.empty(len(raw), dtype=np.int64)
        missing: list[str] = []
        for i, ridx in enumerate(raw.tolist()):
            rec = self.records[ridx]
            fname = rec["filename"]
            path = self._lookup.get(fname)
            if path is None:
                missing.append(fname)
                continue
            paths.append(path)
            styles[i] = int(rec["style_id"])
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} manifest images are missing from RGB roots; first={missing[:5]}"
            )
        if int(styles.max()) >= self.num_styles or int(styles.min()) < 0:
            raise ValueError("style_id outside manifest num_styles")
        return paths, styles


class WikiArtRGBDataset(Dataset):
    """Deterministic 512x512 RGB images in [-1,1] from ordered raw indices."""

    def __init__(self, root: Path, manifest_path: str, image_roots: list[str],
                 raw_index_path: str, resolution: int = 512,
                 q32_cache_path: str | None = None):
        self.resolution = int(resolution)
        if self.resolution != 512:
            raise ValueError("this experiment fixes 512x512 RGB preprocessing")
        index = WikiArtRGBIndex(root, manifest_path, image_roots)
        raw_path = _resolve(Path(root), raw_index_path)
        if not raw_path.is_file():
            raise FileNotFoundError(f"raw_index file is missing: {raw_path}")
        raw = np.load(raw_path)
        self.raw_indices = np.asarray(raw, dtype=np.int64)
        self.paths, self.style_ids = index.resolve_records(self.raw_indices)
        self.num_styles = index.num_styles
        self.root = Path(root)
        self.manifest_path = index.manifest_path
        self.raw_index_path = raw_path
        self.q32_cache = None
        if q32_cache_path is not None:
            q32_path = _resolve(Path(root), q32_cache_path)
            if not q32_path.is_file():
                raise FileNotFoundError(f"Q32 cache is missing: {q32_path}")
            q32 = np.load(q32_path, mmap_mode="r")
            if q32.shape != (len(self.paths), 32, 16, 16) or q32.dtype != np.float16:
                raise ValueError(
                    f"Q32 cache must be float16 {(len(self.paths), 32, 16, 16)}, "
                    f"got {q32.dtype} {q32.shape}: {q32_path}"
                )
            self.q32_cache = q32
            self.q32_cache_path = q32_path

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, pos: int):
        with Image.open(self.paths[pos]) as im:
            rgb = im.convert("RGB").resize((512, 512), Image.BICUBIC)
            arr = np.array(rgb, dtype=np.uint8, copy=True)
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        item = {
            "x": x,
            "style_id": int(self.style_ids[pos]),
            "raw_index": int(self.raw_indices[pos]),
        }
        if self.q32_cache is not None:
            q32 = np.array(self.q32_cache[pos], dtype=np.float16, copy=True)
            item["q32"] = torch.from_numpy(q32)
        return item


def decode_rgb_tensor(path: Path) -> torch.Tensor:
    """Single-file helper used by parity/smoke checks."""
    with Image.open(path) as im:
        rgb = im.convert("RGB").resize((512, 512), Image.BICUBIC)
        arr = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
