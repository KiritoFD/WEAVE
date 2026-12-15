"""Restore downstream latent scale after corrected V2R training.

The corrected style training shrinks the scaled posterior-mean std relative
to A0. Fold a uniform rescale alpha into the exported pair instead:
quant_conv mean rows (0:4) scaled by alpha, decoder post_quant_conv weight
divided by alpha. Reconstruction from the posterior mean is invariant, while
the latent magnitude seen by downstream E/P returns to the A0 scale.

Usage:
    python -m tools.art_vae.rescale_latent \
        --encoder runs/vae_helios/v2r_corrected/vae_encoder.pt \
        --decoder runs/vae_helios/v2r_corrected/s10b_decoder.pt \
        --a0-orig runs/a0/a0_encoder_only.pt \
        --out-dir runs/vae_helios/v2r_corrected/exports_rescaled
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from tools.art_vae.train_ce import _build_s10_decoder
from tools.art_vae.wikiart_data import WikiArtRGBDataset

ROOT = Path(__file__).resolve().parents[2]
SCALING = 0.18215


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class _Encoder:
    def __init__(self, encoder_sd: dict, quant_sd: dict, config: dict, device: str):
        vae = AutoencoderKL.from_config(config)
        vae.encoder.load_state_dict(encoder_sd, strict=True)
        vae.quant_conv.load_state_dict(quant_sd, strict=True)
        self.encoder = vae.encoder.to(device).eval()
        self.quant_conv = vae.quant_conv.to(device).eval()
        self.device = device

    @torch.no_grad()
    def scaled_mean(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            post = DiagonalGaussianDistribution(self.quant_conv(self.encoder(x)))
        return post.mean.float() * SCALING


def _load_v2r_encoder(path: Path, device: str) -> _Encoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return _Encoder(ck["encoder"], ck["quant_conv"], ck["config"], device)


def _load_a0_encoder(path: Path, device: str) -> _Encoder:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    quant = {k[len("quant_conv."):]: v for k, v in sd.items() if k.startswith("quant_conv.")}
    return _Encoder(enc, quant, ck["config"], device)


def _measure_std(enc: _Encoder, images: list[torch.Tensor], device: str) -> float:
    zs = []
    for start in range(0, len(images), 16):
        x = torch.stack(images[start:start + 16]).to(device)
        zs.append(enc.scaled_mean(x).cpu())
    z = torch.cat(zs)
    return float(z.std(unbiased=False))


def _decode_pair(decoder_ck: dict, pqc_weight_alpha: float, z_unscaled: torch.Tensor,
                 device: str) -> torch.Tensor:
    dec = _build_s10_decoder([int(w) for w in decoder_ck["meta"]["widths_forward"]])
    dec.load_state_dict(decoder_ck["state_dict"], strict=True)
    pqc = nn.Conv2d(4, 4, 1)
    pqc.load_state_dict(decoder_ck["post_quant_conv"], strict=True)
    with torch.no_grad():
        w = pqc.weight.clone().to(device)
        w.div_(pqc_weight_alpha)
        dec = dec.to(device).eval()
        return dec(torch.nn.functional.conv2d(z_unscaled.to(device), w,
                                              pqc.bias.to(device))).float()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoder", required=True, type=Path)
    ap.add_argument("--decoder", required=True, type=Path)
    ap.add_argument("--a0-orig", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--manifest", default="data/wikiart_512_raw/wikiart_512_raw_manifest.json")
    ap.add_argument("--image-roots", nargs="+",
                    default=["data/wikiart/train/train", "data/wikiart/test/test"])
    ap.add_argument("--train-index", default="runs/vae_helios/v2_style_ce/data/raw_index_train.npy")
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("CUDA is required for latent rescaling")
    dataset = WikiArtRGBDataset(ROOT, args.manifest, list(args.image_roots),
                                args.train_index, resolution=512)
    g = torch.Generator().manual_seed(args.seed)
    picks = torch.randperm(len(dataset), generator=g)[:args.samples].tolist()
    images = [dataset[j]["x"] for j in picks]

    enc_new = _load_v2r_encoder(args.encoder, args.device)
    enc_a0 = _load_a0_encoder(args.a0_orig, args.device)
    std_new = _measure_std(enc_new, images, args.device)
    std_a0 = _measure_std(enc_a0, images, args.device)
    alpha = float(min(max(std_a0 / max(std_new, 1e-12), 0.90), 1.60))
    print(f"[rescale] std_new={std_new:.6f} std_a0={std_a0:.6f} alpha={alpha:.6f}", flush=True)

    # Reconstruction invariance check on posterior means (unscaled space).
    with torch.no_grad():
        x = torch.stack(images[:16]).to(args.device)
        z_new = enc_new.scaled_mean(x) / SCALING
    dec_ck = torch.load(args.decoder, map_location="cpu", weights_only=False)
    rgb_a = _decode_pair(dec_ck, 1.0, z_new, args.device)
    rgb_b = _decode_pair(dec_ck, alpha, z_new * alpha, args.device)
    inv_err = float((rgb_a - rgb_b).abs().mean().item())
    print(f"[rescale] recon invariance mean|L1|={inv_err:.3e}", flush=True)
    if inv_err > 1e-3:
        raise RuntimeError(f"rescale reconstruction invariance failed: {inv_err}")

    enc_ck = torch.load(args.encoder, map_location="cpu", weights_only=False)
    enc_out = dict(enc_ck)
    quant = {k: v.clone() for k, v in enc_ck["quant_conv"].items()}
    quant["weight"][0:4] *= alpha
    quant["bias"][0:4] *= alpha
    enc_out["quant_conv"] = quant
    enc_out["meta"] = {**enc_ck.get("meta", {}), "latent_rescale_alpha": alpha,
                       "latent_std_before": std_new, "latent_std_a0_target": std_a0}
    dec_out = dict(dec_ck)
    pqc = {k: v.clone() for k, v in dec_ck["post_quant_conv"].items()}
    pqc["weight"] /= alpha
    dec_out["post_quant_conv"] = pqc
    dec_out["meta"] = {**dec_ck.get("meta", {}), "latent_rescale_alpha": alpha,
                       "latent_std_before": std_new, "latent_std_a0_target": std_a0}

    out_dir = _resolve(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_rescaled = _Encoder(enc_out["encoder"], quant, enc_out["config"], args.device)
    std_rescaled = _measure_std(enc_rescaled, images, args.device)
    enc_path = out_dir / "vae_encoder_rescaled.pt"
    dec_path = out_dir / "s10b_decoder_rescaled.pt"
    torch.save(enc_out, enc_path)
    torch.save(dec_out, dec_path)
    meta = {
        "alpha": alpha, "std_before": std_new, "std_a0_target": std_a0,
        "std_after": std_rescaled, "recon_invariance_l1": inv_err,
        "encoder": {"path": str(enc_path), "bytes": enc_path.stat().st_size,
                    "sha256": _sha256_file(enc_path)},
        "decoder": {"path": str(dec_path), "bytes": dec_path.stat().st_size,
                    "sha256": _sha256_file(dec_path)},
    }
    (out_dir / "rescale_manifest.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(meta, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
