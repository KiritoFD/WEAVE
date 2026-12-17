"""Export a CalliVAE snapshot as a diffusers VAE folder plus latent
scale/shift calibration matching the stock stored-latent statistics.

Stored-space convention (DiT S4 cache): z_stored = (mu - SHIFT) * SCALE with
stock SHIFT=1.227033472576295, SCALE=0.17382337054525954. For the new VAE we
choose (scale, shift) so stored latents share the stock global mean/std:
    scale = std_stored_stock / std_mu_new
    shift = mean_mu_new - mean_stored_stock / scale

Usage:
    python -m tools.calligraphy_vae.export --snapshot runs/calli/dual/snapshots/step_16000/vae_ema.pt --out-dir runs/calli/dual_export
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from tools.calligraphy_vae.data import load_gray, load_splits
from tools.calligraphy_vae.evaluate import load_vae_modules

ROOT = Path(__file__).resolve().parents[2]
STOCK_SCALE = 0.17382337054525954
STOCK_SHIFT = 1.227033472576295


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--stock-vae", type=Path, default=ROOT / "pretrained_models/sd-vae-ft-ema")
    ap.add_argument("--splits", type=Path, default=ROOT / "runs/calli/cache/splits.json")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=8192)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    payload = load_splits(args.splits)
    records, split = payload["records"], payload["split"]
    positions = split["train_idx"][:: max(1, len(split["train_idx"]) // args.samples)][:args.samples]

    def mu_stats(source: str, snapshot: Path | None):
        encoder, quant, _dec, _postq = load_vae_modules(source, snapshot, args.stock_vae, args.device)
        zs = []
        with torch.no_grad():
            for start in range(0, len(positions), 128):
                group = positions[start:start + 128]
                x = torch.stack([load_gray(records[p]["path"]) for p in group]).to(args.device)
                x3 = x.float().expand(-1, 3, -1, -1).contiguous(
                    memory_format=torch.channels_last)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    post = DiagonalGaussianDistribution(quant(encoder(x3)))
                zs.append(post.mean.float().cpu())
        z = torch.cat(zs)
        return float(z.mean()), float(z.std(unbiased=False))

    mean_new, std_new = mu_stats("snapshot", args.snapshot)
    mean_stock, std_stock = mu_stats("stock", None)
    stored_mean_stock = (mean_stock - STOCK_SHIFT) * STOCK_SCALE
    stored_std_stock = std_stock * STOCK_SCALE
    scale = stored_std_stock / max(std_new, 1e-12)
    shift = mean_new - stored_mean_stock / scale
    print(f"[export] mu_new mean={mean_new:.6f} std={std_new:.6f} | "
          f"mu_stock mean={mean_stock:.6f} std={std_stock:.6f} | "
          f"stored_stock mean={stored_mean_stock:.6f} std={stored_std_stock:.6f} | "
          f"scale={scale:.8f} shift={shift:.8f}", flush=True)

    vae = AutoencoderKL.from_pretrained(args.stock_vae, torch_dtype=torch.float32,
                                        local_files_only=True)
    ck = torch.load(args.snapshot, map_location="cpu", weights_only=False)
    ema = ck["ema"]
    vae.encoder.load_state_dict({k[len("encoder."):]: v for k, v in ema.items()
                                 if k.startswith("encoder.")}, strict=True)
    vae.quant_conv.load_state_dict({k[len("quant_conv."):]: v for k, v in ema.items()
                                    if k.startswith("quant_conv.")}, strict=True)
    vae.decoder.load_state_dict({k[len("decoder."):]: v for k, v in ema.items()
                                 if k.startswith("decoder.")}, strict=True)
    vae.post_quant_conv.load_state_dict(
        {k[len("post_quant_conv."):]: v for k, v in ema.items()
         if k.startswith("post_quant_conv.")}, strict=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vae.save_pretrained(args.out_dir)
    calib = {
        "scale": scale, "shift": shift,
        "stock_scale": STOCK_SCALE, "stock_shift": STOCK_SHIFT,
        "mu_new_mean": mean_new, "mu_new_std": std_new,
        "mu_stock_mean": mean_stock, "mu_stock_std": std_stock,
        "stored_stock_mean": stored_mean_stock, "stored_stock_std": stored_std_stock,
        "stored_new_mean": (mean_new - shift) * scale,
        "stored_new_std": std_new * scale,
        "samples": len(positions), "snapshot": str(args.snapshot),
    }
    (args.out_dir / "calibration.json").write_text(
        json.dumps(calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] exported to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
