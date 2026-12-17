"""Reconstruction evaluation for CalliVAE arms (val + unseen-char splits).

Metrics: Ink-IoU and skeleton-IoU via DiT src.eval.metrics_ink, edge recall
(own documented definition: Sobel magnitude > 0.35 on [0,1] grayscale,
per-image recall averaged), and LPIPS-Alex.

Usage:
    python -m tools.calligraphy_vae.evaluate --source stock --out runs/calli/C0_eval.json
    python -m tools.calligraphy_vae.evaluate --source snapshot --snapshot runs/calli/dual/snapshots/step_16000/vae_ema.pt --out runs/calli/C4_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from tools.calligraphy_vae.data import load_gray, load_splits

ROOT = Path(__file__).resolve().parents[2]


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_vae_modules(source: str, path: Path | None, stock_vae: Path, device: str):
    vae = AutoencoderKL.from_pretrained(stock_vae, torch_dtype=torch.float32,
                                        local_files_only=True)
    if source == "snapshot":
        ck = torch.load(path, map_location="cpu", weights_only=False)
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
    encoder = vae.encoder.to(device).eval()
    quant = vae.quant_conv.to(device).eval()
    decoder = vae.decoder.to(device).eval()
    postq = vae.post_quant_conv.to(device).eval()
    for mod in (encoder, quant, decoder, postq):
        for p in mod.parameters():
            p.requires_grad_(False)
    return encoder, quant, decoder, postq


def _sobel_mag(x01: torch.Tensor) -> torch.Tensor:
    kx = x01.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3).contiguous()
    gx = F.conv2d(x01, kx, padding=1)
    gy = F.conv2d(x01, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


@torch.no_grad()
def evaluate_split(encoder, quant, decoder, postq, records, positions, lpips_fn,
                   device: str) -> dict:
    from src.eval.metrics_ink import ink_bbox_ssim_iou

    ious, skels, edges, lps = [], [], [], []
    for start in range(0, len(positions), 32):
        group = positions[start:start + 32]
        x = torch.stack([load_gray(records[p]["path"]) for p in group]).to(device)
        x3 = x.float().expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            post = DiagonalGaussianDistribution(quant(encoder(x3)))
            y = decoder(postq(post.mean))
        pred01 = ((y.float().mean(dim=1, keepdim=True) + 1) * 0.5)[:, 0].cpu().numpy()
        tgt01 = ((x.float() + 1) * 0.5)[:, 0].cpu().numpy()
        for i in range(len(group)):
            _ssim, iou, skel = ink_bbox_ssim_iou(
                pred01[i][:, :, None], tgt01[i][:, :, None])
            ious.append(float(iou))
            skels.append(float(skel))
        pm = _sobel_mag(torch.from_numpy(pred01).unsqueeze(1).to(device)) > 0.35
        tm = _sobel_mag(torch.from_numpy(tgt01).unsqueeze(1).to(device)) > 0.35
        rec = (pm & tm).flatten(1).sum(1).float() / tm.flatten(1).sum(1).float().clamp_min(1)
        edges.extend(rec.cpu().tolist())
        with torch.autocast(device_type="cuda", enabled=False):
            lp = lpips_fn(y.float(), x.expand(-1, 3, -1, -1).contiguous()).flatten()
        lps.extend(lp.cpu().tolist())
        del x, x3, y, post
        torch.cuda.empty_cache()
    return {
        "n": len(positions),
        "ink_iou": round(float(np.mean(ious)), 6),
        "skel_iou": round(float(np.mean(skels)), 6),
        "edge_recall": round(float(np.mean(edges)), 6),
        "lpips": round(float(np.mean(lps)), 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=("stock", "snapshot"), required=True)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--stock-vae", type=Path, default=ROOT / "pretrained_models/sd-vae-ft-ema")
    ap.add_argument("--splits", type=Path, default=ROOT / "runs/calli/cache/splits.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.source == "snapshot" and args.snapshot is None:
        raise ValueError("--snapshot is required for snapshot source")

    payload = load_splits(args.splits)
    records, split = payload["records"], payload["split"]
    encoder, quant, decoder, postq = load_vae_modules(
        args.source, args.snapshot, args.stock_vae, args.device)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    out = {
        "source": args.source,
        "snapshot": str(args.snapshot) if args.snapshot else None,
        "val": evaluate_split(encoder, quant, decoder, postq, records,
                              split["val_idx"][:args.samples], lpips_fn, args.device),
        "unseen": evaluate_split(encoder, quant, decoder, postq, records,
                                 split["unseen_idx"][:args.samples], lpips_fn, args.device),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
