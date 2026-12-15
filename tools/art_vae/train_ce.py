"""HELIOS-VAE V2/V3: reconstruction + latent style/content regularisers.

Full WikiArt S10B pool (78,661 train / 2,048 holdout), native 136-style labels.
Initialised from frozen A0 encoder + S10B decoder.

    V2: L = L_rec + lambda_s * CE(H_s(0.18215 * mu), y_style)
    V3: L = L_rec + lambda_s * CE(H_s(z), y_style)
                  + lambda_c * mean_i (1 - cos(H_c(z)_i, Q32(x)_i))

Both regulariser weights are calibrated once on fixed early batches against the
reconstruction latent-gradient norm (style 20%, content 10%). No content head
in V2, no latent sampling change, no architecture change to E/P.

Usage:
    python -m tools.art_vae.train_ce --config configs/vae_helios/v2_style_ce.json --check
    python -m tools.art_vae.train_ce --config configs/vae_helios/v2_style_ce.json
    python -m tools.art_vae.train_ce --config configs/vae_helios/v3_dual_ce.json --check
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import time
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from diffusers.models.autoencoders.vae import Decoder, DiagonalGaussianDistribution
from torch.utils.data import DataLoader, Subset

from tools.art_vae.heads import LatentContentHead, LatentStatsHead, LatentStyleHead
from tools.art_vae.losses import ReconstructionLossTensors, content_cosine_loss
from tools.art_vae.wikiart_data import WikiArtRGBDataset

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- config
@dataclass(frozen=True)
class DataConfig:
    manifest: str
    image_roots: tuple[str, ...]
    train_raw_index: str
    holdout_raw_index: str
    resolution: int = 512
    num_workers: int = 8


@dataclass(frozen=True)
class ModelConfig:
    a0_checkpoint: str
    s10b_checkpoint: str
    scaling_factor: float = 0.18215
    num_styles: int = 136


@dataclass(frozen=True)
class TrainingConfig:
    updates: int = 8192
    stage_a_updates: int = 500
    effective_batch: int = 16
    microbatch_stage_a: int = 8
    microbatch_stage_b: int = 6
    lr_encoder: float = 1e-5
    lr_decoder: float = 5e-6
    lr_head: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 1e-4
    warmup_updates: int = 150
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    precision: str = "bf16"
    compile: bool = True
    fused_adamw: bool = True
    style_grad_share: float = 0.2
    calibration_batches: int = 5
    calibration_microbatch: int = 4
    calibration_seed: int = 4242
    style_weight_min: float = 1e-4
    style_weight_max: float = 10.0
    log_interval: int = 20
    val_interval: int = 500
    val_samples: int = 256
    save_interval: int = 250
    # Corrected V2R flow (defaults preserve the original V2/V3 behaviour).
    head_type: str = "conv"
    head_pretrain_updates: int = 0
    recalibrate_interval: int = 0


@dataclass(frozen=True)
class ReconConfig:
    lam_p: float = 0.5
    beta: float = 1e-4
    kl_reduction: str = "elem"
    lpips_size: int = 512


@dataclass(frozen=True)
class ContentConfig:
    enabled: bool = False
    q32_train_cache: str = ""
    q32_holdout_cache: str = ""
    grad_share: float = 0.1
    weight_min: float = 1e-4
    weight_max: float = 10.0


@dataclass(frozen=True)
class V2Config:
    schema_version: int
    run_name: str
    output_dir: str
    device: str
    seed: int
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    recon: ReconConfig
    content: ContentConfig = field(default_factory=ContentConfig)

    def validate(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")
        if not self.run_name or any(c in self.run_name for c in "/\\"):
            raise ValueError("run_name must be path-safe")
        if not self.device or self.device == "cpu":
            raise ValueError("VAE training is NVIDIA CUDA only")
        t = self.training
        if t.updates <= 0 or not (0 <= t.stage_a_updates < t.updates):
            raise ValueError("invalid updates / stage_a_updates")
        if t.effective_batch <= 0:
            raise ValueError("invalid effective_batch")
        for name in ("microbatch_stage_a", "microbatch_stage_b"):
            mb = getattr(t, name)
            if mb <= 0 or mb > t.effective_batch:
                raise ValueError(f"invalid {name}: {mb}")
        if type(t.compile) is not bool:
            raise TypeError("compile must be a JSON boolean")
        if t.warmup_updates < 0 or t.warmup_updates > t.updates:
            raise ValueError("invalid warmup_updates")
        if not 0.0 <= t.min_lr_ratio <= 1.0:
            raise ValueError("invalid min_lr_ratio")
        if t.precision not in {"bf16", "fp32"}:
            raise ValueError("precision must be bf16 or fp32")
        if t.style_grad_share <= 0 or t.calibration_batches <= 0:
            raise ValueError("invalid style calibration settings")
        if t.calibration_microbatch <= 0 or t.calibration_microbatch > t.effective_batch:
            raise ValueError("invalid calibration_microbatch")
        if len(t.betas) != 2 or any(not 0 <= b < 1 for b in t.betas):
            raise ValueError("invalid AdamW betas")
        if self.model.scaling_factor <= 0 or self.model.num_styles <= 0:
            raise ValueError("invalid model scaling/num_styles")
        if self.data.resolution != 512:
            raise ValueError("training fixes 512x512 RGB preprocessing")
        if self.recon.kl_reduction not in {"elem", "sum"}:
            raise ValueError("invalid KL reduction")
        if self.recon.lam_p < 0 or self.recon.beta < 0:
            raise ValueError("invalid reconstruction coefficients")
        if type(self.content.enabled) is not bool:
            raise TypeError("content.enabled must be a JSON boolean")
        if self.content.enabled:
            if not self.content.q32_train_cache or not self.content.q32_holdout_cache:
                raise ValueError("content.q32_train_cache/q32_holdout_cache are required when enabled")
            if self.content.grad_share <= 0:
                raise ValueError("invalid content grad_share")
            if self.content.weight_min <= 0 or self.content.weight_max < self.content.weight_min:
                raise ValueError("invalid content weight bounds")
        if t.head_type not in {"conv", "stats"}:
            raise ValueError("invalid head_type")
        if not (0 <= t.head_pretrain_updates < t.updates):
            raise ValueError("invalid head_pretrain_updates")
        if t.recalibrate_interval < 0:
            raise ValueError("invalid recalibrate_interval")
        if t.head_pretrain_updates > 0 and t.recalibrate_interval <= 0:
            raise ValueError("corrected flow requires recalibrate_interval > 0")


def _parse_dataclass(cls, payload, name: str):
    if not isinstance(payload, dict):
        raise TypeError(f"{name} must be a JSON object")
    values = dict(payload)
    if cls is DataConfig and "image_roots" in values:
        if not isinstance(values["image_roots"], list) or not all(
            isinstance(v, str) and v for v in values["image_roots"]
        ):
            raise TypeError("data.image_roots must be a list of nonempty strings")
        values["image_roots"] = tuple(values["image_roots"])
    if cls is TrainingConfig and "betas" in values:
        if not isinstance(values["betas"], list) or len(values["betas"]) != 2:
            raise TypeError("training.betas must be a two-element list")
        values["betas"] = tuple(float(v) for v in values["betas"])
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")
    missing = {f.name for f in fields(cls)
               if f.default is MISSING and f.default_factory is MISSING and f.name not in values}
    if missing:
        raise ValueError(f"missing required {name} fields: {sorted(missing)}")
    return cls(**values)


def load_config(path: Path) -> V2Config:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("configuration root must be a JSON object")
    required = {"schema_version", "run_name", "output_dir", "device", "seed", "data", "model", "training", "recon"}
    allowed = required | {"content"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown top-level config fields: {sorted(unknown)}")
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing required top-level config fields: {sorted(missing)}")
    for name in ("seed",):
        if type(payload[name]) is not int:
            raise TypeError(f"{name} must be a JSON integer")
    if type(payload["schema_version"]) is not int:
        raise TypeError("schema_version must be a JSON integer")
    content = (
        _parse_dataclass(ContentConfig, payload["content"], "content")
        if "content" in payload else ContentConfig()
    )
    cfg = V2Config(
        schema_version=payload["schema_version"],
        run_name=payload["run_name"],
        output_dir=payload["output_dir"],
        device=payload["device"],
        seed=payload["seed"],
        data=_parse_dataclass(DataConfig, payload["data"], "data"),
        model=_parse_dataclass(ModelConfig, payload["model"], "model"),
        training=_parse_dataclass(TrainingConfig, payload["training"], "training"),
        recon=_parse_dataclass(ReconConfig, payload["recon"], "recon"),
        content=content,
    )
    cfg.validate()
    return cfg


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- model
def _build_s10_decoder(widths: list[int]) -> Decoder:
    return Decoder(
        in_channels=4,
        out_channels=3,
        up_block_types=["UpDecoderBlock2D"] * 4,
        block_out_channels=list(widths),
        layers_per_block=2,
        norm_num_groups=32,
        act_fn="silu",
        mid_block_add_attention=True,
    )


class VAEV2(nn.Module):
    """A0 encoder + S10B decoder + latent style head (+ optional V3 content head)."""

    def __init__(self, a0_checkpoint: Path, s10b_checkpoint: Path, scaling_factor: float,
                 num_styles: int, device: str, *, use_content_head: bool = False,
                 head_type: str = "conv"):
        super().__init__()
        if head_type not in {"conv", "stats"}:
            raise ValueError(f"unknown head_type: {head_type}")
        self.head_type = head_type
        a0_ck = torch.load(a0_checkpoint, map_location="cpu", weights_only=False)
        if "state_dict" not in a0_ck or "config" not in a0_ck:
            raise ValueError("A0 checkpoint must contain state_dict and config")
        a0 = AutoencoderKL.from_config(a0_ck["config"])
        missing, unexpected = a0.load_state_dict(a0_ck["state_dict"], strict=False)
        if unexpected:
            raise ValueError(f"unexpected A0 checkpoint keys: {unexpected[:5]}")
        if not any(k.startswith("encoder.") for k in a0_ck["state_dict"]):
            raise ValueError("A0 checkpoint does not contain encoder weights")
        self.encoder = a0.encoder
        self.quant_conv = a0.quant_conv
        self.scaling_factor = float(scaling_factor)
        # A0 decoder is unused in V2; release it before moving to GPU.
        del a0

        s10_ck = torch.load(s10b_checkpoint, map_location="cpu", weights_only=False)
        for key in ("state_dict", "post_quant_conv", "meta"):
            if key not in s10_ck:
                raise ValueError(f"S10B checkpoint missing key: {key}")
        widths = [int(w) for w in s10_ck["meta"]["widths_forward"]]
        if widths != [64, 128, 192, 256]:
            raise ValueError(f"unexpected S10B widths: {widths}")
        self.decoder_widths = widths
        self.decoder = _build_s10_decoder(widths)
        self.decoder.load_state_dict(s10_ck["state_dict"], strict=True)
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.post_quant_conv.load_state_dict(s10_ck["post_quant_conv"], strict=True)
        self.style_head = (LatentStatsHead(num_styles=num_styles) if head_type == "stats"
                           else LatentStyleHead(num_styles=num_styles))
        self.content_head = LatentContentHead() if use_content_head else None
        self.a0_config = dict(a0_ck["config"])
        self.s10b_meta = dict(s10_ck["meta"])
        self.to(device)

    def encode(self, x: torch.Tensor, *, compiled: bool = True) -> DiagonalGaussianDistribution:
        enc = self.__dict__.get("_enc_compiled") if compiled else None
        h = enc(x) if enc is not None else self.encoder(x)
        return DiagonalGaussianDistribution(self.quant_conv(h))

    def decode(self, mean: torch.Tensor, *, compiled: bool = True) -> torch.Tensor:
        dec = self.__dict__.get("_dec_compiled") if compiled else None
        projected = self.post_quant_conv(mean)
        return dec(projected) if dec is not None else self.decoder(projected)

    def style_logits(self, z_scaled: torch.Tensor) -> torch.Tensor:
        return self.style_head(z_scaled)

    def content_features(self, z_scaled: torch.Tensor) -> torch.Tensor:
        if self.content_head is None:
            raise RuntimeError("content head is not enabled")
        return self.content_head(z_scaled)

    def enable_compile(self) -> None:
        if self.__dict__.get("_enc_compiled") is not None:
            return
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        # Keep compiled wrappers out of nn.Module registration so exported
        # state_dict keys remain the original A0/S10B parameter names.
        self.__dict__["_enc_compiled"] = torch.compile(self.encoder, dynamic=False)
        self.__dict__["_dec_compiled"] = torch.compile(self.decoder, dynamic=False)

    def set_stage(self, stage: str) -> list[str]:
        if stage not in {"A", "B", "H", "J"}:
            raise ValueError(f"unknown stage: {stage}")
        for p in self.parameters():
            p.requires_grad_(False)
        if stage == "J":
            # Corrected joint training: full VAE (incl. PQC) trainable.
            for p in self.parameters():
                p.requires_grad_(True)
            return ["all_full_vae_joint"]
        names: list[str] = []
        # Style/content heads train in every stage; quant_conv too except in H.
        self.style_head.requires_grad_(True)
        names.append("style_head")
        if self.content_head is not None:
            self.content_head.requires_grad_(True)
            names.append("content_head")
        if stage == "H":
            # Head-pretrain stage: encoder/decoder/quant fully frozen.
            return names
        self.quant_conv.requires_grad_(True)
        names.append("quant_conv")
        if stage == "A":
            tail = [self.encoder.mid_block, self.encoder.conv_norm_out, self.encoder.conv_out]
            for m in tail:
                m.requires_grad_(True)
                names.append(f"encoder.{type(m).__name__}")
        else:
            self.encoder.requires_grad_(True)
            names.append("encoder.full")
            self.decoder.mid_block.requires_grad_(True)
            self.decoder.up_blocks[0].requires_grad_(True)
            names.append("decoder.mid_block")
            names.append("decoder.up_blocks.0")
        # PQC and all other decoder layers stay frozen in every stage.
        self.post_quant_conv.requires_grad_(False)
        return names

    def trainable_parameter_names(self) -> list[str]:
        return [name for name, p in self.named_parameters() if p.requires_grad]


def build_optimizer(model: VAEV2, cfg: V2Config, device: str):
    enc_params = list(model.encoder.parameters()) + list(model.quant_conv.parameters())
    # Full decoder (+PQC) group: frozen layers are skipped by AdamW in A/B/H
    # stages and become trainable only in the corrected joint stage J.
    dec_params = list(model.decoder.parameters()) + list(model.post_quant_conv.parameters())
    head_params = list(model.style_head.parameters())
    if model.content_head is not None:
        head_params += list(model.content_head.parameters())
    groups = [
        {"name": "encoder", "params": enc_params, "lr": cfg.training.lr_encoder},
        {"name": "decoder", "params": dec_params, "lr": cfg.training.lr_decoder},
        {"name": "head", "params": head_params, "lr": cfg.training.lr_head},
    ]
    use_fused = bool(cfg.training.fused_adamw and str(device).startswith("cuda"))
    kwargs = {"betas": tuple(cfg.training.betas), "weight_decay": cfg.training.weight_decay}
    if use_fused:
        kwargs["fused"] = True
    opt = torch.optim.AdamW(groups, **kwargs)
    return opt


def build_scheduler(opt, cfg: V2Config):
    t = cfg.training

    def multiplier(step: int) -> float:
        warm = min(1.0, float(step + 1) / float(max(1, t.warmup_updates)))
        progress = min(1.0, float(step) / float(t.updates))
        cosine = t.min_lr_ratio + (1.0 - t.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return warm * cosine

    return torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def load_lpips(device: str):
    import lpips
    fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


# --------------------------------------------------------------------------- calibration
@torch.no_grad()
def _gather_calibration_batches(dataset: WikiArtRGBDataset, cfg: V2Config, device: str):
    g = torch.Generator().manual_seed(cfg.training.calibration_seed)
    n = len(dataset)
    need = cfg.training.calibration_batches * cfg.training.calibration_microbatch
    if need > n:
        raise ValueError("calibration needs more samples than dataset")
    picks = torch.randperm(n, generator=g)[:need].tolist()
    batches = []
    for i in range(cfg.training.calibration_batches):
        sl = picks[i * cfg.training.calibration_microbatch:(i + 1) * cfg.training.calibration_microbatch]
        recs = [dataset[j] for j in sl]
        x = torch.stack([r["x"] for r in recs]).to(device)
        y = torch.tensor([r["style_id"] for r in recs], dtype=torch.long, device=device)
        q32 = (
            torch.stack([r["q32"] for r in recs]).to(device).float()
            if "q32" in recs[0] else None
        )
        batches.append((x, y, q32))
    return batches


def _median(values: list[float]) -> float:
    values = sorted(values)
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


def calibrate_regularizers(model: VAEV2, dataset: WikiArtRGBDataset, cfg: V2Config,
                           recon_loss: ReconstructionLossTensors, device: str) -> dict:
    """Measure ||grad_z L_rec|| / ||grad_z L_reg|| on fixed batches (median)."""
    batches = _gather_calibration_batches(dataset, cfg, device)
    use_content = model.content_head is not None
    if use_content and batches[0][2] is None:
        raise ValueError("content regularisation requires Q32 targets in the calibration dataset")
    was_training = model.training
    model.eval()
    ratios_s: list[float] = []
    ratios_c: list[float] = []
    for x, style, q32 in batches:
        post = model.encode(x, compiled=False)
        mu = post.mean
        y = model.decode(mu, compiled=False)
        l_rec, _ = recon_loss(x, y, post)
        z_scaled = mu.float() * model.scaling_factor
        logits = model.style_logits(z_scaled)
        l_sty = F.cross_entropy(logits, style)
        g_r, = torch.autograd.grad(l_rec, mu, retain_graph=True)
        g_s, = torch.autograd.grad(l_sty, mu, retain_graph=use_content)
        g_r_norm = g_r.norm()
        ratios_s.append(float((g_r_norm / (g_s.norm() + 1e-12)).detach().cpu()))
        l_con = None
        if use_content:
            l_con = content_cosine_loss(model.content_features(z_scaled), q32)
            g_c, = torch.autograd.grad(l_con, mu, retain_graph=False)
            ratios_c.append(float((g_r_norm / (g_c.norm() + 1e-12)).detach().cpu()))
        del post, mu, y, l_rec, z_scaled, logits, l_sty, g_r, g_s, g_r_norm, l_con
        if use_content:
            del g_c
        torch.cuda.empty_cache()
    if was_training:
        model.train()
    median = _median(ratios_s)
    raw_lambda = float(cfg.training.style_grad_share) * median
    lambda_s = float(min(max(raw_lambda, cfg.training.style_weight_min), cfg.training.style_weight_max))
    out = {
        "ratios_grad_rec_over_style": [round(v, 6) for v in sorted(ratios_s)],
        "median_ratio": round(float(median), 6),
        "target_share": float(cfg.training.style_grad_share),
        "raw_lambda_s": round(raw_lambda, 6),
        "lambda_s": round(lambda_s, 6),
        "clamped": raw_lambda != lambda_s,
    }
    if use_content:
        median_c = _median(ratios_c)
        raw_lambda_c = float(cfg.content.grad_share) * median_c
        lambda_c = float(min(max(raw_lambda_c, cfg.content.weight_min), cfg.content.weight_max))
        out.update({
            "ratios_grad_rec_over_content": [round(v, 6) for v in sorted(ratios_c)],
            "median_ratio_content": round(float(median_c), 6),
            "target_share_content": float(cfg.content.grad_share),
            "raw_lambda_c": round(raw_lambda_c, 6),
            "lambda_c": round(lambda_c, 6),
            "clamped_content": raw_lambda_c != lambda_c,
        })
    return out


def calibrate_encoder_grads(model: VAEV2, dataset: WikiArtRGBDataset, cfg: V2Config,
                            recon_loss: ReconstructionLossTensors, device: str) -> dict:
    """Corrected calibration: ||grad_enc L_rec|| / ||grad_enc L_sty|| (median).

    Gradients are measured on encoder+quant_conv parameters (what the encoder
    actually receives), with the style head already pretrained -- not on mu
    with a freshly initialised head.
    """
    batches = _gather_calibration_batches(dataset, cfg, device)
    enc_params = list(model.encoder.parameters()) + list(model.quant_conv.parameters())
    if not all(p.requires_grad for p in enc_params):
        raise RuntimeError("encoder calibration requires trainable encoder parameters (stage J)")
    was_training = model.training
    ratios: list[float] = []
    torch.cuda.empty_cache()
    for x, style, _q32 in batches:
        # Pass 1 (reconstruction): gradient wrt mu only, then free the decoder
        # graph. Pass 2: encoder-only forward, backpropagate the mu-gradient
        # into encoder parameters (chain rule, mathematically identical).
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=cfg.training.precision == "bf16"):
            post = model.encode(x, compiled=False)
            mu = post.mean
            y = model.decode(mu, compiled=False)
        l_rec, _ = recon_loss(x, y, post)
        g_mu_rec, = torch.autograd.grad(l_rec, mu, retain_graph=False)
        del post, mu, y, l_rec
        torch.cuda.empty_cache()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=cfg.training.precision == "bf16"):
            mu2 = model.encode(x, compiled=False).mean
        g_r = torch.autograd.grad(mu2, enc_params, grad_outputs=g_mu_rec,
                                  retain_graph=False)
        norm_r = math.sqrt(sum(float((g.detach() ** 2).sum().item()) for g in g_r))
        del mu2, g_mu_rec, g_r
        torch.cuda.empty_cache()
        # Style gradient: encoder-only forward + head (no decoder graph).
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=cfg.training.precision == "bf16"):
            mu3 = model.encode(x, compiled=False).mean
            z_scaled = mu3.float() * model.scaling_factor
            l_sty = F.cross_entropy(model.style_logits(z_scaled), style)
        g_s = torch.autograd.grad(l_sty, enc_params, retain_graph=False)
        norm_s = math.sqrt(sum(float((g.detach() ** 2).sum().item()) for g in g_s))
        del mu3, z_scaled, l_sty, g_s
        torch.cuda.empty_cache()
        ratios.append(norm_r / (norm_s + 1e-12))
    model.train(was_training)
    median = _median(ratios)
    raw_lambda = float(cfg.training.style_grad_share) * median
    lambda_s = float(min(max(raw_lambda, cfg.training.style_weight_min), cfg.training.style_weight_max))
    return {
        "calibration_target": "encoder_params",
        "ratios_grad_rec_over_style_encoder": [round(v, 6) for v in sorted(ratios)],
        "median_ratio": round(float(median), 6),
        "target_share": float(cfg.training.style_grad_share),
        "raw_lambda_s": round(raw_lambda, 6),
        "lambda_s": round(lambda_s, 6),
        "clamped": raw_lambda != lambda_s,
    }


# --------------------------------------------------------------------------- validation
@torch.no_grad()
def evaluate_model(model: VAEV2, dataset: WikiArtRGBDataset, cfg: V2Config,
                   lpips_fn, device: str, indices: list[int]) -> dict:
    was_training = model.training
    model.eval()
    l1_sum = mse_sum = lpips_sum = acc_sum = content_sum = 0.0
    count = 0
    has_content = False
    z_mean_sum = z_std_sum = z_rms_sum = 0.0
    ch_mean = torch.zeros(4, dtype=torch.float64, device=device)
    ch_std = torch.zeros(4, dtype=torch.float64, device=device)
    z_batches = 0
    bs = 8
    autocast_enabled = cfg.training.precision == "bf16"
    for start in range(0, len(indices), bs):
        sl = indices[start:start + bs]
        recs = [dataset[j] for j in sl]
        x = torch.stack([r["x"] for r in recs]).to(device)
        style = torch.tensor([r["style_id"] for r in recs], dtype=torch.long, device=device)
        q32 = (
            torch.stack([r["q32"] for r in recs]).to(device).float()
            if "q32" in recs[0] else None
        )
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16, enabled=autocast_enabled):
            post = model.encode(x, compiled=False)
            y = model.decode(post.mean, compiled=False)
        y_f = y.float()
        x_f = x.float()
        l1 = (y_f - x_f).abs().mean()
        mse = (y_f - x_f).pow(2).mean()
        with torch.autocast(device_type=x.device.type, enabled=False):
            lp = lpips_fn(y_f, x_f).mean()
        z_scaled = post.mean.float() * model.scaling_factor
        logits = model.style_logits(z_scaled)
        acc = (logits.argmax(dim=1) == style).float().mean()
        l_con = None
        if q32 is not None:
            has_content = True
            l_con = content_cosine_loss(model.content_features(z_scaled), q32)
        b = len(recs)
        l1_sum += float(l1.detach().cpu()) * b
        mse_sum += float(mse.detach().cpu()) * b
        lpips_sum += float(lp.detach().cpu()) * b
        acc_sum += float(acc.detach().cpu()) * b
        if l_con is not None:
            content_sum += float(l_con.detach().cpu()) * b
        count += b
        zf = z_scaled.detach().float()
        z_mean_sum += float(zf.mean().cpu())
        z_std_sum += float(zf.std().cpu())
        z_rms_sum += float(zf.pow(2).mean().sqrt().cpu())
        ch_mean += zf.mean(dim=(0, 2, 3)).double()
        ch_std += zf.std(dim=(0, 2, 3)).double()
        z_batches += 1
        del x, style, post, y, y_f, x_f, l1, mse, lp, z_scaled, logits, acc, zf, l_con
        if q32 is not None:
            del q32
        torch.cuda.empty_cache()
    if was_training:
        model.train()
    mse = mse_sum / max(count, 1)
    psnr = 10.0 * math.log10(4.0 / max(mse, 1e-12))
    out = {
        "n": count,
        "recon_l1": round(l1_sum / max(count, 1), 6),
        "recon_lpips": round(lpips_sum / max(count, 1), 6),
        "recon_mse": round(mse, 8),
        "recon_psnr": round(psnr, 4),
        "style_acc": round(acc_sum / max(count, 1), 6),
        "z_mean": round(z_mean_sum / max(z_batches, 1), 6),
        "z_std": round(z_std_sum / max(z_batches, 1), 6),
        "z_rms": round(z_rms_sum / max(z_batches, 1), 6),
        "z_ch_mean": [round(float(v) / max(z_batches, 1), 6) for v in ch_mean.cpu()],
        "z_ch_std": [round(float(v) / max(z_batches, 1), 6) for v in ch_std.cpu()],
    }
    if has_content:
        c_loss = content_sum / max(count, 1)
        out["content_loss"] = round(c_loss, 6)
        out["content_cos"] = round(1.0 - c_loss, 6)
    return out


# --------------------------------------------------------------------------- checkpointing
def _cpu_state(module: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_training_state(path: Path, model: VAEV2, opt, sched, step: int, cfg: V2Config,
                        lambda_s: float, lambda_c: float, calibration: dict,
                        best_val: dict | None) -> None:
    payload = {
        "step": step,
        "config": asdict(cfg),
        "lambda_s": lambda_s,
        "lambda_c": lambda_c,
        "calibration": calibration,
        "encoder": _cpu_state(model.encoder),
        "quant_conv": _cpu_state(model.quant_conv),
        "post_quant_conv": _cpu_state(model.post_quant_conv),
        "decoder": _cpu_state(model.decoder),
        "style_head": _cpu_state(model.style_head),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
        "best_val": best_val,
    }
    if model.content_head is not None:
        payload["content_head"] = _cpu_state(model.content_head)
    _atomic_save(payload, path)


def export_inference_snapshot(snapshot_dir: Path, model: VAEV2, cfg: V2Config, step: int,
                              lambda_s: float, lambda_c: float) -> None:
    """Save optimizer-free inference weights (all trainable modules) for a step."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    variant = "v3_dual_ce" if model.content_head is not None else "v2_style_ce"
    meta = {
        "widths_forward": list(model.decoder_widths),
        "stage": variant,
        "updates": int(cfg.training.updates),
        "step": int(step),
        "seed": int(cfg.seed),
        "lambda_s": float(lambda_s),
        "lambda_c": float(lambda_c),
        "needs_post_quant_conv": True,
        "latent_convention": "scaled_posterior_mean_0.18215",
        "source_initialization": "A0 encoder + S10B decoder",
        "style_head_classes": int(cfg.model.num_styles),
        "content_head": model.content_head is not None,
    }
    prefix = f"step{step:05d}"
    _atomic_save({
        "state_dict": _cpu_state(model.decoder),
        "post_quant_conv": _cpu_state(model.post_quant_conv),
        "meta": meta,
    }, snapshot_dir / f"{prefix}_s10b_decoder.pt")
    _atomic_save({
        "encoder": _cpu_state(model.encoder),
        "quant_conv": _cpu_state(model.quant_conv),
        "post_quant_conv": _cpu_state(model.post_quant_conv),
        "config": dict(model.a0_config),
        "meta": {**meta, "scaling_factor": float(model.scaling_factor)},
    }, snapshot_dir / f"{prefix}_vae_encoder.pt")
    _atomic_save({
        "style_head": _cpu_state(model.style_head),
        "meta": {
            "stage": variant,
            "step": int(step),
            "num_styles": int(cfg.model.num_styles),
            "lambda_s": float(lambda_s),
        },
    }, snapshot_dir / f"{prefix}_style_head.pt")
    files = {
        f"{prefix}_s10b_decoder.pt": None,
        f"{prefix}_vae_encoder.pt": None,
        f"{prefix}_style_head.pt": None,
    }
    if model.content_head is not None:
        _atomic_save({
            "content_head": _cpu_state(model.content_head),
            "meta": {
                "stage": variant,
                "step": int(step),
                "lambda_c": float(lambda_c),
            },
        }, snapshot_dir / f"{prefix}_content_head.pt")
        files[f"{prefix}_content_head.pt"] = None
    _atomic_write_json({
        "variant": variant,
        "step": int(step),
        "lambda_s": float(lambda_s),
        "lambda_c": float(lambda_c),
        "files": {name: (snapshot_dir / name).stat().st_size for name in files},
    }, snapshot_dir / f"{prefix}_meta.json")


def export_final_models(out_dir: Path, model: VAEV2, cfg: V2Config, step: int,
                        lambda_s: float, lambda_c: float, calibration: dict,
                        best_val: dict | None) -> dict:
    variant = "v3_dual_ce" if model.content_head is not None else "v2_style_ce"
    s10_path = out_dir / "s10b_decoder.pt"
    enc_path = out_dir / "vae_encoder.pt"
    head_path = out_dir / "style_head.pt"
    _atomic_save({
        "state_dict": _cpu_state(model.decoder),
        "post_quant_conv": _cpu_state(model.post_quant_conv),
        "meta": {
            "widths_forward": list(model.decoder_widths),
            "stage": variant,
            "updates": int(cfg.training.updates),
            "step": int(step),
            "seed": int(cfg.seed),
            "lambda_s": float(lambda_s),
            "lambda_c": float(lambda_c),
            "needs_post_quant_conv": True,
            "latent_convention": "scaled_posterior_mean_0.18215",
            "source_initialization": "A0 encoder + S10B decoder",
            "style_head_classes": int(cfg.model.num_styles),
            "content_head": model.content_head is not None,
        },
    }, s10_path)
    _atomic_save({
        "encoder": _cpu_state(model.encoder),
        "quant_conv": _cpu_state(model.quant_conv),
        "post_quant_conv": _cpu_state(model.post_quant_conv),
        "config": dict(model.a0_config),
        "meta": {
            "stage": variant,
            "updates": int(cfg.training.updates),
            "step": int(step),
            "seed": int(cfg.seed),
            "lambda_s": float(lambda_s),
            "lambda_c": float(lambda_c),
            "scaling_factor": float(model.scaling_factor),
            "latent_convention": "scaled_posterior_mean_0.18215",
            "style_head_classes": int(cfg.model.num_styles),
            "content_head": model.content_head is not None,
        },
    }, enc_path)
    _atomic_save({
        "style_head": _cpu_state(model.style_head),
        "meta": {
            "stage": variant,
            "step": int(step),
            "num_styles": int(cfg.model.num_styles),
            "lambda_s": float(lambda_s),
        },
    }, head_path)
    export = {
        "s10b_decoder": {"path": str(s10_path), "bytes": s10_path.stat().st_size, "sha256": _sha256_file(s10_path)},
        "vae_encoder": {"path": str(enc_path), "bytes": enc_path.stat().st_size, "sha256": _sha256_file(enc_path)},
        "style_head": {"path": str(head_path), "bytes": head_path.stat().st_size, "sha256": _sha256_file(head_path)},
        "lambda_s": float(lambda_s),
        "lambda_c": float(lambda_c),
        "calibration": calibration,
        "best_val": best_val,
    }
    if model.content_head is not None:
        content_path = out_dir / "content_head.pt"
        _atomic_save({
            "content_head": _cpu_state(model.content_head),
            "meta": {
                "stage": variant,
                "step": int(step),
                "lambda_c": float(lambda_c),
            },
        }, content_path)
        export["content_head"] = {
            "path": str(content_path), "bytes": content_path.stat().st_size, "sha256": _sha256_file(content_path),
        }
    _atomic_write_json(export, out_dir / "export.json")
    return export


# --------------------------------------------------------------------------- main
def _check_assets(cfg: V2Config) -> dict:
    paths = {
        "manifest": _resolve(cfg.data.manifest),
        "train_raw_index": _resolve(cfg.data.train_raw_index),
        "holdout_raw_index": _resolve(cfg.data.holdout_raw_index),
        "a0_checkpoint": _resolve(cfg.model.a0_checkpoint),
        "s10b_checkpoint": _resolve(cfg.model.s10b_checkpoint),
    }
    if cfg.content.enabled:
        paths["q32_train_cache"] = _resolve(cfg.content.q32_train_cache)
        paths["q32_holdout_cache"] = _resolve(cfg.content.q32_holdout_cache)
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing {name}: {path}")
    for root in cfg.data.image_roots:
        p = _resolve(root)
        if not p.is_dir():
            raise FileNotFoundError(f"missing image root: {p}")
    return {k: str(v) for k, v in paths.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    assets = _check_assets(cfg)
    out_dir = _resolve(cfg.output_dir)
    q32_train = cfg.content.q32_train_cache if cfg.content.enabled else None
    q32_holdout = cfg.content.q32_holdout_cache if cfg.content.enabled else None
    if args.check:
        train_ds = WikiArtRGBDataset(
            ROOT, cfg.data.manifest, list(cfg.data.image_roots),
            cfg.data.train_raw_index, resolution=cfg.data.resolution,
            q32_cache_path=q32_train,
        )
        holdout_ds = WikiArtRGBDataset(
            ROOT, cfg.data.manifest, list(cfg.data.image_roots),
            cfg.data.holdout_raw_index, resolution=cfg.data.resolution,
            q32_cache_path=q32_holdout,
        )
        print(json.dumps({
            "status": "READY",
            "config": str(args.config),
            "assets": assets,
            "output_dir": str(out_dir),
            "train_rows": len(train_ds),
            "holdout_rows": len(holdout_ds),
            "num_styles": train_ds.num_styles,
            "train_style_ids": [int(train_ds.style_ids.min()), int(train_ds.style_ids.max())],
            "content_enabled": cfg.content.enabled,
            "q32_train_shape": list(train_ds.q32_cache.shape) if train_ds.q32_cache is not None else None,
            "q32_holdout_shape": list(holdout_ds.q32_cache.shape) if holdout_ds.q32_cache is not None else None,
        }, indent=2, ensure_ascii=False))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VAE training")
    device = cfg.device
    if not str(device).startswith("cuda"):
        raise ValueError("device must be a CUDA device")
    out_dir.mkdir(parents=True, exist_ok=True)
    last_path = out_dir / "last.pt"
    final_path = out_dir / "final.pt"
    if final_path.exists() and not args.resume:
        raise FileExistsError(f"final checkpoint already exists: {final_path}")
    if last_path.exists() and not args.resume:
        raise FileExistsError(f"run has last.pt; pass --resume to continue: {last_path}")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = WikiArtRGBDataset(
        ROOT, cfg.data.manifest, list(cfg.data.image_roots),
        cfg.data.train_raw_index, resolution=cfg.data.resolution,
        q32_cache_path=q32_train,
    )
    holdout_ds = WikiArtRGBDataset(
        ROOT, cfg.data.manifest, list(cfg.data.image_roots),
        cfg.data.holdout_raw_index, resolution=cfg.data.resolution,
        q32_cache_path=q32_holdout,
    )
    if train_ds.num_styles != cfg.model.num_styles or holdout_ds.num_styles != cfg.model.num_styles:
        raise ValueError("manifest num_styles does not match config.model.num_styles")
    print(f"[Data] train={len(train_ds)} holdout={len(holdout_ds)} styles={cfg.model.num_styles} "
          f"content={cfg.content.enabled} manifest={train_ds.manifest_path}", flush=True)

    model = VAEV2(_resolve(cfg.model.a0_checkpoint), _resolve(cfg.model.s10b_checkpoint),
                  cfg.model.scaling_factor, cfg.model.num_styles, device,
                  use_content_head=cfg.content.enabled, head_type=cfg.training.head_type)
    content_params = sum(p.numel() for p in model.content_head.parameters()) if model.content_head is not None else 0
    print(f"[Model] params encoder={sum(p.numel() for p in model.encoder.parameters()):,} "
          f"decoder={sum(p.numel() for p in model.decoder.parameters()):,} "
          f"style_head={sum(p.numel() for p in model.style_head.parameters()):,} "
          f"content_head={content_params:,}", flush=True)

    lpips_fn = load_lpips(device)
    recon_loss = ReconstructionLossTensors(
        lpips_fn=lpips_fn,
        lam_p=cfg.recon.lam_p,
        beta=cfg.recon.beta,
        kl_reduction=cfg.recon.kl_reduction,
        lpips_size=cfg.recon.lpips_size,
    ).to(device)

    opt = build_optimizer(model, cfg, device)
    sched = build_scheduler(opt, cfg)

    start_step = 0
    calibration = None
    lambda_s = float(min(max(0.05, cfg.training.style_weight_min), cfg.training.style_weight_max))
    lambda_c = 0.0
    best_val = None
    if args.resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        model.encoder.load_state_dict(ck["encoder"], strict=True)
        model.quant_conv.load_state_dict(ck["quant_conv"], strict=True)
        model.post_quant_conv.load_state_dict(ck["post_quant_conv"], strict=True)
        model.decoder.load_state_dict(ck["decoder"], strict=True)
        model.style_head.load_state_dict(ck["style_head"], strict=True)
        if model.content_head is not None:
            if "content_head" not in ck:
                raise ValueError("content head enabled but checkpoint has no content_head state")
            model.content_head.load_state_dict(ck["content_head"], strict=True)
        elif "content_head" in ck:
            raise ValueError("checkpoint has content_head state but config content is disabled")
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        lambda_s = float(ck["lambda_s"])
        lambda_c = float(ck.get("lambda_c", 0.0))
        calibration = ck.get("calibration")
        best_val = ck.get("best_val")
        if ck.get("rng_torch") is not None:
            torch.set_rng_state(ck["rng_torch"])
        if ck.get("rng_cuda"):
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        if ck.get("rng_numpy") is not None:
            np.random.set_state(ck["rng_numpy"])
        if ck.get("rng_python") is not None:
            random.setstate(ck["rng_python"])
        print(f"[Resume] loaded {last_path} step={start_step} lambda_s={lambda_s} lambda_c={lambda_c}", flush=True)

    corrected = cfg.training.head_pretrain_updates > 0
    if corrected:
        stage = "H" if start_step < cfg.training.head_pretrain_updates else "J"
    else:
        stage = "A" if start_step < cfg.training.stage_a_updates else "B"
    names = model.set_stage(stage)
    model.train()
    if calibration is None and not corrected:
        calibration = calibrate_regularizers(model, train_ds, cfg, recon_loss, device)
        lambda_s = float(calibration["lambda_s"])
        lambda_c = float(calibration.get("lambda_c", 0.0))
        print(f"[Calib] {json.dumps(calibration)}", flush=True)
    elif calibration is None and corrected and stage == "J":
        calibration = calibrate_encoder_grads(model, train_ds, cfg, recon_loss, device)
        lambda_s = float(calibration["lambda_s"])
        print(f"[Calib] {json.dumps(calibration)}", flush=True)
    if cfg.training.compile:
        model.enable_compile()
        print(f"[Compile] enabled for encoder+decoder; TORCHINDUCTOR_CACHE_DIR="
              f"{__import__('os').environ.get('TORCHINDUCTOR_CACHE_DIR', '<default>')}", flush=True)

    # Deterministic multi-epoch order; each epoch gets its own fixed permutation.
    n_batches_needed = cfg.training.updates
    bs = cfg.training.effective_batch
    batches_per_epoch = len(train_ds) // bs
    if batches_per_epoch <= 0:
        raise ValueError("effective_batch exceeds dataset size")
    batch_sampler: list[list[int]] = []
    epoch = 0
    while len(batch_sampler) < n_batches_needed:
        g = torch.Generator().manual_seed(cfg.seed + 1000 + epoch)
        perm = torch.randperm(len(train_ds), generator=g).tolist()
        batch_sampler.extend(perm[i:i + bs] for i in range(0, batches_per_epoch * bs, bs))
        epoch += 1
    batch_sampler = batch_sampler[:n_batches_needed]
    if len(batch_sampler) != n_batches_needed:
        raise RuntimeError("batch sampler length mismatch")
    remaining_batches = batch_sampler[start_step:]
    loader_kwargs = {"batch_sampler": remaining_batches,
                     "num_workers": cfg.data.num_workers, "pin_memory": True,
                     "persistent_workers": cfg.data.num_workers > 0}
    if cfg.data.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_indices = list(range(min(cfg.training.val_samples, len(holdout_ds))))

    metrics_path = out_dir / "metrics.jsonl"
    log_path = out_dir / "train.log"

    def log_line(line: str) -> None:
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def write_metric(rec: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    log_line(f"[Run] {cfg.run_name} updates={cfg.training.updates} stage_a={cfg.training.stage_a_updates} "
             f"head_type={cfg.training.head_type} head_pretrain={cfg.training.head_pretrain_updates} "
             f"recalibrate_interval={cfg.training.recalibrate_interval} "
             f"eff_batch={cfg.training.effective_batch} micro_a={cfg.training.microbatch_stage_a} "
             f"micro_b={cfg.training.microbatch_stage_b} compile={cfg.training.compile} "
             f"seed={cfg.seed} lambda_s={lambda_s:.6f} lambda_c={lambda_c:.6f}")
    log_line(f"[Stage {stage}] trainable={names}")

    stat_keys = ["rec", "l1", "lpips", "kl", "sty", "acc", "z_abs"]
    if cfg.content.enabled:
        stat_keys.append("con")
    acc_stats = {k: torch.zeros((), device=device) for k in stat_keys}
    t0 = time.time()
    steps_run = 0
    step = start_step
    autocast_enabled = cfg.training.precision == "bf16"

    for batch in train_loader:
        step += 1
        steps_run += 1
        if corrected and stage == "H" and step == cfg.training.head_pretrain_updates + 1:
            stage = "J"
            names = model.set_stage(stage)
            model.train()
            calibration = calibrate_encoder_grads(model, train_ds, cfg, recon_loss, device)
            lambda_s = float(calibration["lambda_s"])
            log_line(f"[Stage J] step={step} unfrozen={names} micro={cfg.training.microbatch_stage_b} "
                     f"calibration={json.dumps(calibration)}")
        elif step == cfg.training.stage_a_updates + 1 and stage == "A":
            stage = "B"
            names = model.set_stage(stage)
            model.train()
            log_line(f"[Stage B] step={step} unfrozen={names} micro={cfg.training.microbatch_stage_b}")
        x = batch["x"].to(device, non_blocking=True)
        style = batch["style_id"].to(device, non_blocking=True)
        q32 = batch["q32"].to(device, non_blocking=True).float() if cfg.content.enabled else None
        for k in acc_stats:
            acc_stats[k].zero_()
        opt.zero_grad(set_to_none=True)
        mb = cfg.training.microbatch_stage_a if stage in ("A", "H") else cfg.training.microbatch_stage_b
        chunk_ranges = [(a, min(a + mb, cfg.training.effective_batch))
                        for a in range(0, cfg.training.effective_batch, mb)]
        for a, z in chunk_ranges:
            xc = x[a:z]
            yc = style[a:z]
            weight = float(z - a) / float(cfg.training.effective_batch)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                post = model.encode(xc)
                yhat = model.decode(post.mean) if stage != "H" else None
            z_scaled = post.mean.float() * model.scaling_factor
            logits = model.style_logits(z_scaled)
            l_sty = F.cross_entropy(logits, yc)
            if stage == "H":
                loss = l_sty * weight
                loss.backward()
                acc_stats["sty"] += l_sty.detach() * weight
                acc_stats["acc"] += (logits.argmax(dim=1) == yc).float().mean().detach() * weight
                acc_stats["z_abs"] += post.mean.detach().float().abs().mean() * weight
                del post, yhat, z_scaled, logits, l_sty, loss
                continue
            l_rec, parts = recon_loss(xc, yhat, post)
            l_con = None
            if cfg.content.enabled:
                l_con = content_cosine_loss(model.content_features(z_scaled), q32[a:z])
                loss = (l_rec + lambda_s * l_sty + lambda_c * l_con) * weight
            else:
                loss = (l_rec + lambda_s * l_sty) * weight
            loss.backward()
            acc_stats["rec"] += l_rec.detach() * weight
            acc_stats["l1"] += parts["l1"] * weight
            acc_stats["lpips"] += parts["lpips"] * weight
            acc_stats["kl"] += parts["kl_elem"] * weight
            acc_stats["sty"] += l_sty.detach() * weight
            acc_stats["acc"] += (logits.argmax(dim=1) == yc).float().mean().detach() * weight
            acc_stats["z_abs"] += post.mean.detach().float().abs().mean() * weight
            if l_con is not None:
                acc_stats["con"] += l_con.detach() * weight
            del post, yhat, l_rec, parts, z_scaled, logits, l_sty, l_con, loss
        params = [p for grp in opt.param_groups for p in grp["params"] if p.grad is not None]
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.training.grad_clip)
        opt.step()
        sched.step()
        del x, style, q32
        if (corrected and stage == "J" and cfg.training.recalibrate_interval > 0
                and step % cfg.training.recalibrate_interval == 0
                and step < cfg.training.updates):
            fresh = calibrate_encoder_grads(model, train_ds, cfg, recon_loss, device)
            new_lambda = float(fresh["lambda_s"])
            lambda_s = float(min(max(0.5 * lambda_s + 0.5 * new_lambda,
                                     cfg.training.style_weight_min),
                                 cfg.training.style_weight_max))
            calibration = {**(calibration or {}), "recalibration_step": step,
                           "lambda_s": round(lambda_s, 6), "fresh": fresh}
            log_line(f"[Recalib] step={step} fresh_lambda_s={new_lambda:.6f} lambda_s={lambda_s:.6f}")

        if step % cfg.training.log_interval == 0 or step == start_step + 1:
            el = time.time() - t0
            vals = {k: float(v.detach().cpu()) for k, v in acc_stats.items()}
            lrs = [round(float(v), 8) for v in sched.get_last_lr()]
            rec = {
                "type": "train",
                "step": step,
                "stage": stage,
                "rec": round(vals["rec"], 6),
                "l1": round(vals["l1"], 6),
                "lpips": round(vals["lpips"], 6),
                "kl_elem": round(vals["kl"], 6),
                "style_ce": round(vals["sty"], 6),
                "style_acc": round(vals["acc"], 6),
                "z_abs_mean": round(vals["z_abs"], 6),
                "lambda_s": round(lambda_s, 6),
                "grad_norm": round(float(gn.detach().cpu()), 4),
                "lrs": lrs,
                "elapsed_sec": round(el, 2),
                "img_per_sec": round(cfg.training.effective_batch * steps_run / max(el, 1e-6), 2),
                "eta_min": round((cfg.training.updates - step) * el / max(steps_run, 1) / 60.0, 1),
            }
            if cfg.content.enabled:
                rec["content_loss"] = round(vals["con"], 6)
                rec["content_cos"] = round(1.0 - vals["con"], 6)
                rec["lambda_c"] = round(lambda_c, 6)
            write_metric(rec)
            log_line(f"  [step {step:4d}/{cfg.training.updates}] {stage} "
                     f"rec={rec['rec']:.4f} l1={rec['l1']:.4f} lpips={rec['lpips']:.4f} "
                     f"kl={rec['kl_elem']:.5f} sty={rec['style_ce']:.4f} acc={rec['style_acc']:.3f} "
                     + (f"con={rec['content_loss']:.4f} " if cfg.content.enabled else "")
                     + f"zabs={rec['z_abs_mean']:.4f} gn={rec['grad_norm']:.2f} "
                     f"lr={lrs} {rec['img_per_sec']:.1f} img/s eta={rec['eta_min']:.1f}min")
            finite_keys = ["rec", "l1", "lpips", "kl_elem", "style_ce", "grad_norm"]
            if cfg.content.enabled:
                finite_keys.append("content_loss")
            if not all(math.isfinite(rec[k]) for k in finite_keys):
                raise RuntimeError(f"non-finite training statistics at step {step}: {rec}")

        if step % cfg.training.val_interval == 0 or step == cfg.training.updates:
            val = evaluate_model(model, holdout_ds, cfg, lpips_fn, device, val_indices)
            vrec = {"type": "val", "step": step, "stage": stage, **val}
            write_metric(vrec)
            log_line(f"  [VAL {step:4d}] {json.dumps(val, ensure_ascii=False)}")
            if best_val is None or val["recon_lpips"] < best_val.get("recon_lpips", 1e9):
                best_val = {"step": step, **val}
            if not math.isfinite(val["recon_l1"]) or not math.isfinite(val["recon_lpips"]):
                raise RuntimeError(f"non-finite validation metrics at step {step}: {val}")

        if step % cfg.training.save_interval == 0 or step == cfg.training.updates:
            save_training_state(last_path, model, opt, sched, step, cfg, lambda_s, lambda_c, calibration, best_val)
            export_inference_snapshot(out_dir / "inference", model, cfg, step, lambda_s, lambda_c)
            log_line(f"  [save] {last_path} step={step} (+ inference snapshot)")

    if step != cfg.training.updates:
        raise RuntimeError(f"training ended at step {step}, expected {cfg.training.updates}")
    wall = time.time() - t0
    save_training_state(last_path, model, opt, sched, step, cfg, lambda_s, lambda_c, calibration, best_val)
    export = export_final_models(out_dir, model, cfg, step, lambda_s, lambda_c, calibration, best_val)
    summary = {
        "run_name": cfg.run_name,
        "status": "DONE",
        "config": asdict(cfg),
        "assets": assets,
        "step": step,
        "lambda_s": round(lambda_s, 6),
        "lambda_c": round(lambda_c, 6),
        "wall_sec": round(wall, 2),
        "wall_min": round(wall / 60.0, 2),
        "img_per_sec": round(cfg.training.effective_batch * steps_run / max(wall, 1e-6), 2),
        "exports": export,
        "final_val": best_val,
    }
    _atomic_write_json(summary, out_dir / "run_summary.json")
    log_line(f"[DONE] {cfg.run_name} wall={summary['wall_min']}min final_val={best_val}")


if __name__ == "__main__":
    main()
