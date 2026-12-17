"""Re-encode the full clean7 scan set into the CalliVAE dual-reg latent space.

Writes an isolated cache directory with the same shard layout as DiT's
tools/pred_bias/binary/cache.py (shard_*.npz with latents/img_ids/names),
using the new VAE and the (scale, shift) calibrated by export.py so stored
latents match stock stored-latent statistics.

Usage:
    python -m tools.calligraphy_vae.cache_s4 \
        --vae-dir runs/calli/dual_export \
        --out-dir runs/calli/s4_latents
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
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_binary(path: str) -> np.ndarray:
    with Image.open(path) as im:
        if im.mode != "L" or im.size != (256, 256):
            raise ValueError(f"expected 256x256 mode-L PNG, got {im.mode} {im.size}: {path}")
        arr = np.asarray(im)
    if not ((arr == 0) | (arr == 255)).all():
        raise ValueError(f"expected binary PNG: {path}")
    return arr


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vae-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--csv", type=Path, default=ROOT / "assets/clean7/train.csv")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--shard", type=int, default=16384)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    calib = json.loads((args.vae_dir / "calibration.json").read_text(encoding="utf-8"))
    scale, shift = float(calib["scale"]), float(calib["shift"])
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        import csv
        rows = [(int(r["img_id"]), r["image_path"]) for r in csv.DictReader(f)]
    assert len({i for i, _ in rows}) == len(rows)
    out = args.out_dir
    if out.exists() and any(out.glob("shard_*.npz")):
        raise FileExistsError(f"cache already exists in {out}; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    vae = AutoencoderKL.from_pretrained(args.vae_dir, torch_dtype=torch.float16,
                                        local_files_only=True)
    vae.eval().requires_grad_(False).to(args.device, memory_format=torch.channels_last)
    t0 = time.time()
    shards = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, first in enumerate(range(0, len(rows), args.shard)):
            part = rows[first:first + args.shard]
            ids = np.array([i for i, _ in part], dtype=np.int64)
            names = np.array([Path(p).name for _, p in part])
            latents = np.empty((len(part), 4, 32, 32), dtype=np.float16)
            buffer = torch.empty((len(part), 4, 32, 32), device=args.device, dtype=torch.float16)
            for begin in range(0, len(part), args.batch):
                paths = [p for _, p in part[begin:begin + args.batch]]
                pixels = np.stack(list(pool.map(_load_binary, paths)))
                x = torch.from_numpy(pixels).to(args.device, dtype=torch.float16)
                x = x.div_(127.5).sub_(1)[:, None].expand(-1, 3, -1, -1).contiguous(
                    memory_format=torch.channels_last)
                z = vae.encode(x).latent_dist.mode()
                z = (z.float() - shift) * scale
                buffer[begin:begin + len(paths)] = z.half()
            latents[:] = buffer.cpu().numpy()
            if not np.isfinite(latents).all():
                raise FloatingPointError(f"non-finite latent in shard {index}")
            path = out / f"shard_{index:05d}.npz"
            with path.open("xb") as stream:
                np.savez(stream, latents=latents, img_ids=ids, names=names)
            with np.load(path, allow_pickle=False) as saved:
                for key, expected in (("img_ids", ids), ("names", names), ("latents", latents)):
                    if not np.array_equal(saved[key], expected):
                        raise ValueError(f"readback mismatch for {key} in {path}")
            shards.append({"path": str(path), "size": path.stat().st_size, "rows": len(part)})
            print(f"verified {path.name} after {time.time() - t0:.1f}s", flush=True)

    report = {
        "rows": len(rows), "encoded": sum(s["rows"] for s in shards),
        "train_csv": {"path": str(args.csv), "size": args.csv.stat().st_size},
        "vae_path": str(args.vae_dir), "scaling_factor": scale, "shift_factor": shift,
        "shards": shards, "seconds": round(time.time() - t0, 1),
        "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
    }
    (out / "cache_complete.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("CACHE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
