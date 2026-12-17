"""Build the filtered clean7 splits and cache stock-VAE posterior means.

Stages:
  splits: filter train.csv to dataset_group="new", compute deterministic
          unseen-char / source-group val / train splits, write splits.json.
  cache:  encode the train split with sd-vae-ft-ema (posterior mean, fp16
          memmap) for cheap head pretraining.

Usage:
    python -m tools.calligraphy_vae.cache --stage splits --out-dir runs/calli/cache
    python -m tools.calligraphy_vae.cache --stage cache --out-dir runs/calli/cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL

from tools.calligraphy_vae.data import (CalliDataset, build_splits, load_records,
                                        load_splits, save_splits)

ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_splits(csv_path: Path, out_dir: Path, *, seed: int, glyph_min_count: int) -> dict:
    records, meta = load_records(csv_path)
    split = build_splits(records, seed=seed, glyph_min_count=glyph_min_count)
    info = save_splits(split, records, meta, out_dir / "splits.json")
    print(f"[splits] filtered={len(records)} train={len(split['train_idx'])} "
          f"val={len(split['val_idx'])} unseen={len(split['unseen_idx'])} "
          f"vocab={len(split['glyph_vocab'])} multi_groups={len(split['multi_groups'])} "
          f"manifest={info}", flush=True)
    return info


def stage_cache(splits_path: Path, vae_path: Path, out_dir: Path, *, batch: int) -> dict:
    payload = load_splits(splits_path)
    records, split = payload["records"], payload["split"]
    train_idx = split["train_idx"]
    latent_path = out_dir / "latents_train.npy"
    labels_path = out_dir / "labels_train.npz"
    if latent_path.exists() or labels_path.exists():
        raise FileExistsError(f"cache outputs already exist in {out_dir}; refusing to overwrite")
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float16,
                                        local_files_only=True)
    vae.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    mm = np.lib.format.open_memmap(latent_path, mode="w+", dtype=np.float16,
                                   shape=(len(train_idx), 4, 32, 32))
    glyph = np.full(len(train_idx), -1, dtype=np.int64)
    writer = np.empty(len(train_idx), dtype=np.int64)
    script = np.empty(len(train_idx), dtype=np.int64)
    vocab = split["glyph_vocab"]
    dataset = CalliDataset(records, vocab)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(train_idx), batch):
            positions = train_idx[start:start + batch]
            with ThreadPoolExecutor(max_workers=12) as pool:
                items = list(pool.map(lambda p: dataset[p], positions))
            x = torch.stack([it["x"] for it in items]).to("cuda", non_blocking=True)
            x3 = x.half().expand(-1, 3, -1, -1).contiguous(
                memory_format=torch.channels_last)
            # x already in [-1,1] from CalliDataset (uint8/127.5-1 in fp32).
            z = vae.encode(x3).latent_dist.mode()
            mm[start:start + len(positions)] = z.float().cpu().numpy().astype(np.float16)
            for j, item in enumerate(items):
                glyph[start + j] = int(item["glyph"])
                writer[start + j] = int(item["writer"])
                script[start + j] = int(item["script"])
            if (start // batch) % 20 == 0:
                print(f"  [cache] {min(start + batch, len(train_idx))}/{len(train_idx)} "
                      f"{time.time() - t0:.1f}s", flush=True)
    mm.flush()
    del mm
    np.savez(labels_path, glyph=glyph, writer=writer, script=script,
             pos=np.asarray(train_idx, dtype=np.int64))
    report = {
        "rows": len(train_idx), "latents": str(latent_path),
        "latents_sha256": _sha256_file(latent_path),
        "labels": str(labels_path), "labels_sha256": _sha256_file(labels_path),
        "vae_path": str(vae_path), "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "cache_manifest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[cache] DONE {report}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("splits", "cache"), required=True)
    ap.add_argument("--csv", type=Path, default=ROOT / "assets/clean7/train.csv")
    ap.add_argument("--vae-path", type=Path,
                    default=ROOT / "pretrained_models/sd-vae-ft-ema")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/calli/cache")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--glyph-min-count", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "splits":
        stage_splits(args.csv, args.out_dir, seed=args.seed,
                     glyph_min_count=args.glyph_min_count)
    else:
        stage_cache(args.out_dir / "splits.json", args.vae_path, args.out_dir,
                    batch=args.batch)


if __name__ == "__main__":
    main()
