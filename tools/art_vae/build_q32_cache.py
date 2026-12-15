"""Build frozen ConvNeXt/Stiefel Q32 content targets for HELIOS-VAE V3.

Q32(x) = Stiefel polar quotient of grayscale ConvNeXt-Tiny Stage-3 features
(384x16x16, 256x256 grayscale input) projected by the fixed 384x32 basis from
the V32/V2 asset lineage. Targets are stored as float16 (N,32,16,16) memmaps in
raw-index order, matching the V2 train/holdout row order exactly.

Usage:
    python -m tools.art_vae.build_q32_cache --out-dir runs/vae_helios/v3_dual_ce/data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model.conditioning import ConvNeXtTinyStage3Extractor, extract_cnx_q32
from tools.art_vae.wikiart_data import WikiArtRGBDataset

ROOT = Path(__file__).resolve().parents[2]


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_stiefel_basis(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "W_stiefel_cnx" in payload:
        w = payload["W_stiefel_cnx"]
    elif "stiefel" in payload and "W_stiefel_cnx" in payload["stiefel"]:
        w = payload["stiefel"]["W_stiefel_cnx"]
    else:
        raise KeyError(f"no W_stiefel_cnx in {path}")
    w = w.float().contiguous()
    if tuple(w.shape) != (384, 32):
        raise ValueError(f"unexpected Stiefel basis shape: {tuple(w.shape)}")
    return w


def build_split(name: str, dataset: WikiArtRGBDataset, extractor: ConvNeXtTinyStage3Extractor,
                w_stiefel: torch.Tensor, out_path: Path, *, batch_size: int, workers: int,
                device: str) -> dict:
    n = len(dataset)
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, 32, 16, 16))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )
    done = 0
    norm_sum = 0.0
    t0 = time.time()
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True).float()
        rgb01 = (x + 1.0) * 0.5
        p16 = extractor.extract_gray_layout(rgb01)
        q32 = extract_cnx_q32(p16, w_stiefel.to(device)).half()
        if not bool(torch.isfinite(q32).all()):
            raise RuntimeError(f"non-finite Q32 at {name} rows {done}:{done + len(q32)}")
        arr = q32.cpu().numpy()
        mm[done:done + len(arr)] = arr
        norm_sum += float(q32.float().norm(dim=1).mean().item()) * len(arr)
        done += len(arr)
        if done % (batch_size * 50) < batch_size:
            el = time.time() - t0
            print(f"  [{name}] {done}/{n} {done / max(el, 1e-6):.1f} img/s", flush=True)
    if done != n:
        raise RuntimeError(f"{name} rows mismatch: {done} != {n}")
    mm.flush()
    del mm
    el = time.time() - t0
    print(f"[{name}] wrote {out_path} rows={n} {n / max(el, 1e-6):.1f} img/s", flush=True)
    return {
        "path": str(out_path.relative_to(ROOT)) if out_path.is_relative_to(ROOT) else str(out_path),
        "shape": [n, 32, 16, 16],
        "dtype": "float16",
        "bytes": out_path.stat().st_size,
        "sha256": _sha256_file(out_path),
        "mean_channel_norm": round(norm_sum / max(n, 1), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/wikiart_512_raw/wikiart_512_raw_manifest.json")
    ap.add_argument("--image-roots", nargs="+", default=[
        "data/wikiart/train/train", "data/wikiart/test/test",
    ])
    ap.add_argument("--train-index", default="runs/vae_helios/v2_style_ce/data/raw_index_train.npy")
    ap.add_argument("--holdout-index", default="runs/vae_helios/v2_style_ce/data/raw_index_holdout.npy")
    ap.add_argument("--cnx-cache", default="runs/vae_helios/v2_style_ce_7k/old_assets/final_cnx_assets.pt")
    ap.add_argument("--out-dir", default="runs/vae_helios/v3_dual_ce/data")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required to build Q32 targets")
    out_dir = _resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cnx_path = _resolve(args.cnx_cache)
    w_stiefel = _load_stiefel_basis(cnx_path)
    extractor = ConvNeXtTinyStage3Extractor(device=args.device).eval()
    for p in extractor.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    train_ds = WikiArtRGBDataset(
        ROOT, args.manifest, list(args.image_roots), args.train_index, resolution=512,
    )
    hold_ds = WikiArtRGBDataset(
        ROOT, args.manifest, list(args.image_roots), args.holdout_index, resolution=512,
    )
    train_info = build_split(
        "train", train_ds, extractor, w_stiefel, out_dir / "q32_train.npy",
        batch_size=args.batch_size, workers=args.workers, device=args.device,
    )
    hold_info = build_split(
        "holdout", hold_ds, extractor, w_stiefel, out_dir / "q32_holdout.npy",
        batch_size=args.batch_size, workers=args.workers, device=args.device,
    )
    meta = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "recipe": (
            "RGB 512 BICUBIC [-1,1] -> [0,1] -> BT.601 gray -> bilinear 256x256 -> "
            "frozen ConvNeXt-Tiny Stage-3 (features[:6], 384x16x16) -> per-image channel "
            "whitening/L2 sqrt(384) -> zero-mean spatial -> fixed Stiefel polar quotient "
            "W(384,32) -> (32,16,16) float16"
        ),
        "manifest": args.manifest,
        "image_roots": list(args.image_roots),
        "train_raw_index": args.train_index,
        "holdout_raw_index": args.holdout_index,
        "cnx_cache": args.cnx_cache,
        "cnx_cache_sha256": _sha256_file(cnx_path),
        "stiefel_basis_sha256": hashlib.sha256(w_stiefel.numpy().tobytes()).hexdigest(),
        "train": train_info,
        "holdout": hold_info,
        "wall_sec": round(time.time() - t0, 2),
    }
    meta_path = out_dir / "q32_cache_manifest.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {meta_path} wall={meta['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
