"""CalliVAE training: head pretraining on cached stock latents, then joint
full-VAE training with glyph/writer regularisers calibrated on encoder
parameter gradients (recalibrated every 1000 steps, EMA-smoothed).

Arms are config-selected: recon (C1), glyph (C2), writer (C3), dual (C4).
Usage:
    python -m tools.calligraphy_vae.train --config tools/calligraphy_vae/configs/dual.json --stage all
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
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from torch.utils.data import DataLoader

from tools.calligraphy_vae.calibrate import clamp_lambda, cosine_between, grad_norm, median
from tools.calligraphy_vae.data import CalliDataset, collate, load_splits, make_step_batches
from tools.calligraphy_vae.heads import GlyphHead, WriterHead
from tools.calligraphy_vae.losses import (edge_loss, ink_balanced_charbonnier,
                                          kl_elem, masked_writer_ce, pair_margin_loss)

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataConfig:
    splits_json: str
    cache_dir: str


@dataclass(frozen=True)
class ModelConfig:
    vae_path: str


@dataclass(frozen=True)
class TrainConfig:
    run_name: str
    output_dir: str
    use_glyph: bool = False
    use_writer: bool = False
    updates: int = 16000
    pretrain_steps: int = 1000
    pretrain_lr: float = 1e-3
    effective_batch: int = 32
    microbatch: int = 8
    lr_encoder: float = 5e-5
    lr_decoder: float = 3e-5
    lr_head: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 1e-4
    warmup_updates: int = 300
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    precision: str = "bf16"
    compile: bool = True
    fused_adamw: bool = True
    ema_decay: float = 0.999
    ramp_steps: int = 1000
    recalibrate_interval: int = 1000
    share_glyph: float = 0.35
    share_writer: float = 0.35
    weight_min: float = 1e-4
    weight_max: float = 10.0
    calibration_batches: int = 5
    calibration_microbatch: int = 4
    calibration_seed: int = 4242
    log_interval: int = 20
    val_interval: int = 1000
    val_samples: int = 512
    ckpt_interval: int = 1000
    seed: int = 42
    num_workers: int = 8


@dataclass(frozen=True)
class ReconConfig:
    lpips_weight: float = 0.3
    edge_weight: float = 0.1
    beta_kl: float = 1e-4
    pair_weight: float = 0.5


@dataclass(frozen=True)
class CalliConfig:
    data: DataConfig
    model: ModelConfig
    training: TrainConfig
    recon: ReconConfig = field(default_factory=ReconConfig)

    def validate(self) -> None:
        t = self.training
        if not t.run_name or any(c in t.run_name for c in "/\\"):
            raise ValueError("run_name must be path-safe")
        if t.updates <= 0 or t.pretrain_steps < 0:
            raise ValueError("invalid updates/pretrain_steps")
        if t.effective_batch != 32 or t.microbatch not in (4, 8) or 32 % t.microbatch:
            raise ValueError("CalliVAE fixes effective_batch=32, microbatch in {4,8}")
        if t.pretrain_steps > 0 and (t.use_glyph or t.use_writer):
            pass
        if len(t.betas) != 2 or any(not 0 <= b < 1 for b in t.betas):
            raise ValueError("invalid betas")
        if t.precision not in {"bf16", "fp32"}:
            raise ValueError("invalid precision")
        if t.share_glyph <= 0 or t.share_writer <= 0:
            raise ValueError("invalid gradient shares")
        if t.ramp_steps < 0 or t.recalibrate_interval < 0:
            raise ValueError("invalid ramp/recalib settings")


def _parse_dataclass(cls, payload, name: str):
    if not isinstance(payload, dict):
        raise TypeError(f"{name} must be a JSON object")
    values = dict(payload)
    if cls is TrainConfig and "betas" in values:
        values["betas"] = tuple(float(v) for v in values["betas"])
    unknown = set(values) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")
    missing = {f.name for f in fields(cls)
               if f.default is MISSING and f.default_factory is MISSING and f.name not in values}
    if missing:
        raise ValueError(f"missing required {name} fields: {sorted(missing)}")
    return cls(**values)


def load_config(path: Path) -> CalliConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"data", "model", "training"}
    allowed = required | {"recon"}
    unknown = set(payload) - allowed
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    missing = required - set(payload)
    if missing:
        raise ValueError(f"missing required config fields: {sorted(missing)}")
    cfg = CalliConfig(
        data=_parse_dataclass(DataConfig, payload["data"], "data"),
        model=_parse_dataclass(ModelConfig, payload["model"], "model"),
        training=_parse_dataclass(TrainConfig, payload["training"], "training"),
        recon=_parse_dataclass(ReconConfig, payload["recon"], "recon") if "recon" in payload else ReconConfig(),
    )
    cfg.validate()
    return cfg


def _resolve(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


class CalliVAE(nn.Module):
    """Stock SD-VAE (full) + optional glyph/writer training-only heads."""

    def __init__(self, vae_path: Path, num_chars: int, num_writers: int,
                 use_glyph: bool, use_writer: bool, device: str):
        super().__init__()
        vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=torch.float32,
                                            local_files_only=True)
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        self.decoder = vae.decoder
        self.post_quant_conv = vae.post_quant_conv
        del vae
        self.glyph_head = GlyphHead(num_chars) if use_glyph else None
        self.writer_head = WriterHead(num_writers) if use_writer else None
        self.to(device=device, memory_format=torch.channels_last)
        self.__dict__["_enc_compiled"] = None
        self.__dict__["_dec_compiled"] = None

    def vae_params(self):
        return (list(self.encoder.parameters()) + list(self.quant_conv.parameters()),
                list(self.decoder.parameters()) + list(self.post_quant_conv.parameters()))

    def head_params(self):
        params = []
        if self.glyph_head is not None:
            params += list(self.glyph_head.parameters())
        if self.writer_head is not None:
            params += list(self.writer_head.parameters())
        return params

    def encode_post(self, x1: torch.Tensor, *, compiled: bool = True):
        x3 = x1.float().expand(-1, 3, -1, -1).contiguous(
            memory_format=torch.channels_last)
        enc = self.__dict__.get("_enc_compiled") if compiled else None
        h = enc(x3) if enc is not None else self.encoder(x3)
        return DiagonalGaussianDistribution(self.quant_conv(h))

    def decode(self, mean: torch.Tensor, *, compiled: bool = True) -> torch.Tensor:
        dec = self.__dict__.get("_dec_compiled") if compiled else None
        projected = self.post_quant_conv(mean)
        return dec(projected) if dec is not None else self.decoder(projected)

    def enable_compile(self) -> None:
        if self.__dict__.get("_enc_compiled") is not None:
            return
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        self.__dict__["_enc_compiled"] = torch.compile(self.encoder, dynamic=False)
        self.__dict__["_dec_compiled"] = torch.compile(self.decoder, dynamic=False)


def _cpu_state(module: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def load_lpips(device: str):
    import lpips

    fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    for p in fn.parameters():
        p.requires_grad_(False)
    return fn


def recon_loss(model: CalliVAE, x: torch.Tensor, y3: torch.Tensor, post,
               lpips_fn, cfg: CalliConfig):
    """Returns (total incl. KL, parts dict of detached tensors)."""
    x1 = x.float()
    y1 = y3.float().mean(dim=1, keepdim=True)  # 3ch decoder -> gray mean
    ink = ink_balanced_charbonnier(y1, x1)
    edge = edge_loss(y1, x1)
    with torch.autocast(device_type=y3.device.type, enabled=False):
        lp = lpips_fn(y3.float(), x1.expand(-1, 3, -1, -1).contiguous()).mean()
    kl = kl_elem(post.mean, post.logvar)
    total = ink + cfg.recon.lpips_weight * lp + cfg.recon.edge_weight * edge \
        + cfg.recon.beta_kl * kl
    parts = {"ink": ink.detach(), "lpips": lp.detach(), "edge": edge.detach(),
             "kl": kl.detach()}
    return total, parts


def _allowed_mask(meta: dict, device: str) -> torch.Tensor:
    n = int(meta["num_writers"])
    allowed = torch.zeros(2, n, dtype=torch.bool)
    for w in meta["kai_writers"]:
        allowed[0, int(w)] = True
    for w in meta["xing_writers"]:
        allowed[1, int(w)] = True
    return allowed.to(device)


def _calibration_batches(dataset: CalliDataset, train_idx: list[int], cfg: CalliConfig,
                         device: str):
    g = torch.Generator().manual_seed(cfg.training.calibration_seed)
    need = cfg.training.calibration_batches * cfg.training.calibration_microbatch
    picks = [train_idx[i] for i in torch.randperm(len(train_idx), generator=g)[:need].tolist()]
    batches = []
    for i in range(cfg.training.calibration_batches):
        items = [dataset[p] for p in picks[i * cfg.training.calibration_microbatch:
                                           (i + 1) * cfg.training.calibration_microbatch]]
        batches.append((
            torch.stack([it["x"] for it in items]).to(device),
            torch.tensor([it["glyph"] for it in items], dtype=torch.long, device=device),
            torch.tensor([it["writer"] for it in items], dtype=torch.long, device=device),
            torch.tensor([it["script"] for it in items], dtype=torch.long, device=device),
        ))
    return batches


def calibrate(model: CalliVAE, batches, lpips_fn, cfg: CalliConfig,
              allowed: torch.Tensor) -> dict:
    """Encoder-param gradient ratios for glyph/writer heads (mu-chain trick)."""
    enc_params, _ = model.vae_params()
    enc_params = list(enc_params)
    autocast_on = cfg.training.precision == "bf16"
    ratios_g: list[float] = []
    ratios_w: list[float] = []
    cosines: list[float] = []
    was_training = model.training
    model.eval()
    torch.cuda.empty_cache()
    for x, glyph, writer, script in batches:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
            post = model.encode_post(x, compiled=False)
            mu = post.mean
            y = model.decode(mu, compiled=False)
        l_rec, _ = recon_loss(model, x, y, post, lpips_fn, cfg)
        g_mu_rec, = torch.autograd.grad(l_rec, mu, retain_graph=False)
        del post, mu, y, l_rec
        torch.cuda.empty_cache()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
            mu2 = model.encode_post(x, compiled=False).mean
        g_r = torch.autograd.grad(mu2, enc_params, grad_outputs=g_mu_rec, retain_graph=False)
        norm_r = grad_norm(g_r)
        del mu2, g_mu_rec, g_r
        torch.cuda.empty_cache()
        grads_g = grads_w = None
        if model.glyph_head is not None and bool((glyph >= 0).any()):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
                mu3 = model.encode_post(x, compiled=False).mean
                logits = model.glyph_head(mu3)
                mask = glyph >= 0
                loss_g = F.cross_entropy(logits[mask].float(), glyph[mask])
            grads_g = torch.autograd.grad(loss_g, enc_params, retain_graph=False)
            ratios_g.append(norm_r / (grad_norm(grads_g) + 1e-12))
            del mu3, logits, loss_g
            torch.cuda.empty_cache()
        if model.writer_head is not None:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
                mu4 = model.encode_post(x, compiled=False).mean
                logits_w = model.writer_head(mu4)
                loss_w = masked_writer_ce(logits_w, writer, script, allowed)
            grads_w = torch.autograd.grad(loss_w, enc_params, retain_graph=False)
            ratios_w.append(norm_r / (grad_norm(grads_w) + 1e-12))
            del mu4, logits_w, loss_w
            torch.cuda.empty_cache()
        if grads_g is not None and grads_w is not None:
            cosines.append(cosine_between(grads_g, grads_w))
        if grads_g is not None:
            del grads_g
        if grads_w is not None:
            del grads_w
    model.train(was_training)
    out: dict = {"calibration_target": "encoder_params"}
    if ratios_g:
        med = median(ratios_g)
        out["glyph"] = {"ratios": [round(v, 6) for v in sorted(ratios_g)],
                        "median_ratio": round(med, 6),
                        "raw_lambda": round(cfg.training.share_glyph * med, 6),
                        "lambda": clamp_lambda(cfg.training.share_glyph * med,
                                               cfg.training.weight_min, cfg.training.weight_max)}
    if ratios_w:
        med = median(ratios_w)
        out["writer"] = {"ratios": [round(v, 6) for v in sorted(ratios_w)],
                         "median_ratio": round(med, 6),
                         "raw_lambda": round(cfg.training.share_writer * med, 6),
                         "lambda": clamp_lambda(cfg.training.share_writer * med,
                                                cfg.training.weight_min, cfg.training.weight_max)}
    if cosines:
        out["cosine_glyph_writer"] = round(float(np.mean(cosines)), 6)
    return out


def pretrain_heads(cfg: CalliConfig, num_chars: int, num_writers: int,
                   allowed: torch.Tensor) -> dict:
    """Train glyph/writer heads on cached stock latents. Returns head state dicts."""
    t = cfg.training
    cache_dir = _resolve(cfg.data.cache_dir)
    latents = np.load(cache_dir / "latents_train.npy", mmap_mode="r")
    labels = np.load(cache_dir / "labels_train.npz")
    glyph_all = labels["glyph"]
    writer_all = labels["writer"]
    script_all = labels["script"]
    device = "cuda:0"
    glyph_head = GlyphHead(num_chars).to(device) if t.use_glyph else None
    writer_head = WriterHead(num_writers).to(device) if t.use_writer else None
    params = []
    if glyph_head is not None:
        params += list(glyph_head.parameters())
    if writer_head is not None:
        params += list(writer_head.parameters())
    opt = torch.optim.AdamW(params, lr=t.pretrain_lr, betas=tuple(t.betas),
                            weight_decay=t.weight_decay, fused=True)

    def mult(step: int) -> float:
        warm = min(1.0, float(step + 1) / 50.0)
        prog = min(1.0, step / max(1, t.pretrain_steps))
        return warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, mult)
    g = torch.Generator().manual_seed(t.seed)
    n = len(glyph_all)
    batch = 256
    step = 0
    while step < t.pretrain_steps:
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, batch):
            if step >= t.pretrain_steps:
                break
            idx = perm[start:start + batch]
            z = torch.from_numpy(np.asarray(latents[idx.numpy()])).to(device).float()
            loss = z.new_zeros(())
            glyph = torch.tensor(glyph_all[idx.numpy()], dtype=torch.long, device=device)
            writer = torch.tensor(writer_all[idx.numpy()], dtype=torch.long, device=device)
            script = torch.tensor(script_all[idx.numpy()], dtype=torch.long, device=device)
            if glyph_head is not None:
                mask = glyph >= 0
                if bool(mask.any()):
                    loss = loss + F.cross_entropy(glyph_head(z)[mask].float(), glyph[mask])
            if writer_head is not None:
                loss = loss + masked_writer_ce(writer_head(z), writer, script, allowed)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0 or step == 1:
                print(f"  [pretrain] step {step}/{t.pretrain_steps} loss={float(loss.detach()):.4f}",
                      flush=True)
    state: dict = {"step": step}
    if glyph_head is not None:
        state["glyph_head"] = {k: v.detach().cpu() for k, v in glyph_head.state_dict().items()}
    if writer_head is not None:
        state["writer_head"] = {k: v.detach().cpu() for k, v in writer_head.state_dict().items()}
    return state


def _build_scheduler(opt, cfg: CalliConfig):
    t = cfg.training

    def mult(step: int) -> float:
        warm = min(1.0, float(step + 1) / float(max(1, t.warmup_updates)))
        prog = min(1.0, float(step) / float(max(1, t.updates)))
        return warm * (t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, mult)


@torch.no_grad()
def evaluate_val(model: CalliVAE, dataset: CalliDataset, indices: list[int],
                 lpips_fn, cfg: CalliConfig, allowed: torch.Tensor) -> dict:
    was_training = model.training
    model.eval()
    iou_sum = lp_sum = 0.0
    g_correct = g_count = w_correct = w_count = 0
    autocast_on = cfg.training.precision == "bf16"
    for start in range(0, len(indices), 32):
        items = [dataset[p] for p in indices[start:start + 32]]
        x = torch.stack([it["x"] for it in items]).to("cuda")
        glyph = torch.tensor([it["glyph"] for it in items], dtype=torch.long, device="cuda")
        writer = torch.tensor([it["writer"] for it in items], dtype=torch.long, device="cuda")
        script = torch.tensor([it["script"] for it in items], dtype=torch.long, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
            post = model.encode_post(x, compiled=False)
            y = model.decode(post.mean, compiled=False)
        pred01 = (y.float().mean(dim=1, keepdim=True) + 1) * 0.5
        tgt01 = (x.float() + 1) * 0.5
        pm = pred01[:, 0] < 0.5
        tm = tgt01[:, 0] < 0.5
        inter = (pm & tm).flatten(1).sum(1).float()
        union = (pm | tm).flatten(1).sum(1).float()
        iou_sum += float((inter / union.clamp_min(1)).sum().item())
        with torch.autocast(device_type="cuda", enabled=False):
            lp_sum += float(lpips_fn(y.float(), x.expand(-1, 3, -1, -1).contiguous())
                            .flatten().sum().item())
        if model.glyph_head is not None:
            mask = glyph >= 0
            if bool(mask.any()):
                pred_g = model.glyph_head(post.mean).argmax(1)
                g_correct += int((pred_g[mask] == glyph[mask]).sum().item())
                g_count += int(mask.sum().item())
        if model.writer_head is not None:
            logits = model.writer_head(post.mean)
            masked = logits.masked_fill(~allowed[script], -1e4)
            w_correct += int((masked.argmax(1) == writer).sum().item())
            w_count += len(items)
        del x, y, post
        torch.cuda.empty_cache()
    if was_training:
        model.train()
    n = max(len(indices), 1)
    return {
        "n": len(indices), "ink_iou": round(iou_sum / n, 6),
        "lpips": round(lp_sum / n, 6),
        "glyph_acc": round(g_correct / max(g_count, 1), 6) if g_count else None,
        "writer_acc_masked": round(w_correct / max(w_count, 1), 6) if w_count else None,
    }


def export_snapshot(out_dir: Path, model: CalliVAE, ema_params: list[torch.Tensor],
                    step: int, cfg: CalliConfig, lambdas: dict) -> None:
    enc_params, dec_params = model.vae_params()
    all_params = enc_params + dec_params
    if len(ema_params) != len(all_params):
        raise RuntimeError("EMA parameter count mismatch")
    ema_sd = {n: p.detach().cpu() for (n, _), p in zip(model.named_parameters(), ema_params)
              if n.startswith(("encoder.", "quant_conv.", "decoder.", "post_quant_conv."))}
    meta = {"step": step, "arm": cfg.training.run_name, "lambdas": lambdas,
            "config": asdict(cfg), "weights": "ema"}
    _atomic_save({"ema": ema_sd, "meta": meta}, out_dir / f"step_{step:05d}" / "vae_ema.pt")
    heads = {"meta": meta}
    if model.glyph_head is not None:
        heads["glyph_head"] = _cpu_state(model.glyph_head)
    if model.writer_head is not None:
        heads["writer_head"] = _cpu_state(model.writer_head)
    _atomic_save(heads, out_dir / f"step_{step:05d}" / "heads.pt")
    _atomic_write_json(meta, out_dir / f"step_{step:05d}" / "meta.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--stage", choices=("pretrain", "joint", "all"), default="all")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg.training
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CalliVAE training")
    device = "cuda:0"
    payload = load_splits(_resolve(cfg.data.splits_json))
    records, meta, split = payload["records"], payload["meta"], payload["split"]
    num_chars = len(split["glyph_vocab"])
    num_writers = int(meta["num_writers"])
    allowed = _allowed_mask(meta, device)
    out_dir = _resolve(t.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(t.seed)
    np.random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.cuda.manual_seed_all(t.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    head_state = None
    if (t.use_glyph or t.use_writer) and args.stage in ("pretrain", "all"):
        pre_path = out_dir / "heads_pretrain.pt"
        if pre_path.is_file() and not args.resume:
            head_state = torch.load(pre_path, map_location="cpu", weights_only=False)
            print(f"[pretrain] loaded existing {pre_path}", flush=True)
        else:
            head_state = pretrain_heads(cfg, num_chars, num_writers, allowed)
            _atomic_save(head_state, pre_path)
            print(f"[pretrain] saved {pre_path}", flush=True)
    if args.stage == "pretrain":
        return

    model = CalliVAE(_resolve(cfg.model.vae_path), num_chars, num_writers,
                     t.use_glyph, t.use_writer, device)
    if head_state is not None:
        if model.glyph_head is not None and "glyph_head" in head_state:
            model.glyph_head.load_state_dict(head_state["glyph_head"], strict=True)
        if model.writer_head is not None and "writer_head" in head_state:
            model.writer_head.load_state_dict(head_state["writer_head"], strict=True)
    enc_params, dec_params = model.vae_params()
    groups = [
        {"name": "encoder", "params": list(enc_params), "lr": t.lr_encoder},
        {"name": "decoder", "params": list(dec_params), "lr": t.lr_decoder},
    ]
    head_params = model.head_params()
    if head_params:
        groups.append({"name": "head", "params": head_params, "lr": t.lr_head})
    opt_kwargs = {"betas": tuple(t.betas), "weight_decay": t.weight_decay}
    if t.fused_adamw:
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(groups, **opt_kwargs)
    sched = _build_scheduler(opt, cfg)
    lpips_fn = load_lpips(device)
    dataset = CalliDataset(records, split["glyph_vocab"])

    ema_params = [p.detach().clone() for p in enc_params + dec_params]
    start_step = 0
    lambda_g = lambda_w = 0.0
    calibration = None
    last_path = out_dir / "last.pt"
    if args.resume and last_path.is_file():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        start_step = int(ck["step"])
        model.encoder.load_state_dict(ck["encoder"], strict=True)
        model.quant_conv.load_state_dict(ck["quant_conv"], strict=True)
        model.decoder.load_state_dict(ck["decoder"], strict=True)
        model.post_quant_conv.load_state_dict(ck["post_quant_conv"], strict=True)
        if model.glyph_head is not None:
            model.glyph_head.load_state_dict(ck["glyph_head"], strict=True)
        if model.writer_head is not None:
            model.writer_head.load_state_dict(ck["writer_head"], strict=True)
        ema_params = [v.detach().clone().to(device) for v in ck["ema_params"]]
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        lambda_g = float(ck.get("lambda_g", 0.0))
        lambda_w = float(ck.get("lambda_w", 0.0))
        calibration = ck.get("calibration")
        torch.set_rng_state(ck["rng_torch"])
        if ck.get("rng_cuda"):
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        print(f"[Resume] step={start_step} lambda_g={lambda_g} lambda_w={lambda_w}", flush=True)
    elif last_path.exists() and not args.resume:
        raise FileExistsError(f"run has last.pt; pass --resume to continue: {last_path}")

    model.train()
    batches_all = make_step_batches(split, t.updates, seed=t.seed, batch=t.effective_batch)
    if calibration is None and (t.use_glyph or t.use_writer) and start_step == 0:
        calib = _calibration_batches(dataset, split["train_idx"], cfg, device)
        calibration = calibrate(model, calib, lpips_fn, cfg, allowed)
        if "glyph" in calibration:
            lambda_g = float(calibration["glyph"]["lambda"])
        if "writer" in calibration:
            lambda_w = float(calibration["writer"]["lambda"])
        print(f"[Calib] {json.dumps(calibration)}", flush=True)
    if t.compile:
        model.enable_compile()
        print("[Compile] enabled for encoder+decoder", flush=True)
    train_loader = DataLoader(
        dataset, batch_sampler=batches_all[start_step:], collate_fn=collate,
        num_workers=t.num_workers, pin_memory=True, persistent_workers=t.num_workers > 0,
        prefetch_factor=2 if t.num_workers > 0 else None,
    )
    val_indices = split["val_idx"][:t.val_samples]
    metrics_path = out_dir / "metrics.jsonl"
    log_path = out_dir / "train.log"

    def log_line(line: str) -> None:
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def write_metric(rec: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save_state(path: Path, step: int) -> None:
        payload = {
            "step": step, "config": asdict(cfg),
            "encoder": _cpu_state(model.encoder), "quant_conv": _cpu_state(model.quant_conv),
            "decoder": _cpu_state(model.decoder),
            "post_quant_conv": _cpu_state(model.post_quant_conv),
            "ema_params": [p.detach().cpu() for p in ema_params],
            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
            "lambda_g": lambda_g, "lambda_w": lambda_w, "calibration": calibration,
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all(),
            "rng_numpy": np.random.get_state(), "rng_python": random.getstate(),
        }
        if model.glyph_head is not None:
            payload["glyph_head"] = _cpu_state(model.glyph_head)
        if model.writer_head is not None:
            payload["writer_head"] = _cpu_state(model.writer_head)
        _atomic_save(payload, path)

    log_line(f"[Run] {t.run_name} updates={t.updates} use_glyph={t.use_glyph} "
             f"use_writer={t.use_writer} lr_enc={t.lr_encoder} lr_dec={t.lr_decoder} "
             f"lr_head={t.lr_head} lambda_g={lambda_g:.6f} lambda_w={lambda_w:.6f}")
    stat_keys = ["rec", "ink", "lpips", "edge", "kl", "glyph", "glyph_acc",
                 "writer", "writer_acc", "pair"]
    acc_stats = {k: torch.zeros((), device=device) for k in stat_keys}
    autocast_on = t.precision == "bf16"
    t0 = time.time()
    steps_run = 0
    step = start_step
    for batch in train_loader:
        step += 1
        steps_run += 1
        ramp = min(1.0, step / max(1, t.ramp_steps)) if t.ramp_steps > 0 else 1.0
        x = batch["x"].to(device, non_blocking=True)
        glyph = batch["glyph"].to(device, non_blocking=True)
        writer = batch["writer"].to(device, non_blocking=True)
        script = batch["script"].to(device, non_blocking=True)
        for k in acc_stats:
            acc_stats[k].zero_()
        opt.zero_grad(set_to_none=True)
        for start in range(0, t.effective_batch, t.microbatch):
            sl = slice(start, min(start + t.microbatch, t.effective_batch))
            xc, gc, wc, sc = x[sl], glyph[sl], writer[sl], script[sl]
            weight = float(sl.stop - sl.start) / float(t.effective_batch)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=autocast_on):
                post = model.encode_post(xc)
                y = model.decode(post.mean)
            l_rec, parts = recon_loss(model, xc, y, post, lpips_fn, cfg)
            loss = l_rec
            l_glyph = l_writer = l_pair = w_logits = None
            if t.use_glyph and model.glyph_head is not None:
                g_logits = model.glyph_head(post.mean)
                mask = gc >= 0
                if bool(mask.any()):
                    l_glyph = F.cross_entropy(g_logits[mask].float(), gc[mask])
                    loss = loss + ramp * lambda_g * l_glyph
                    acc_stats["glyph_acc"] += (g_logits[mask].argmax(1) == gc[mask]).float().mean().detach() * weight
            if t.use_writer and model.writer_head is not None:
                w_logits = model.writer_head(post.mean)
                l_writer = masked_writer_ce(w_logits, wc, sc, allowed)
                pair_part = w_logits.new_zeros(())
                pair_starts = (8, 16) if t.microbatch == 8 else (8, 12, 16, 20)
                if start in pair_starts:
                    pair_part = pair_margin_loss(w_logits, wc, wc)
                loss = loss + ramp * lambda_w * (l_writer + cfg.recon.pair_weight * pair_part)
                l_pair = pair_part.detach()
                masked_acc = (w_logits.masked_fill(~allowed[sc], -1e4).argmax(1) == wc).float().mean()
                acc_stats["writer_acc"] += masked_acc.detach() * weight
            chunk_loss = loss * weight
            chunk_loss.backward()
            acc_stats["rec"] += l_rec.detach() * weight
            acc_stats["ink"] += parts["ink"] * weight
            acc_stats["lpips"] += parts["lpips"] * weight
            acc_stats["edge"] += parts["edge"] * weight
            acc_stats["kl"] += parts["kl"] * weight
            if l_glyph is not None:
                acc_stats["glyph"] += l_glyph.detach() * weight
            if l_writer is not None:
                acc_stats["writer"] += l_writer.detach() * weight
            if l_pair is not None:
                acc_stats["pair"] += l_pair * weight
            del post, y, l_rec, parts, loss, chunk_loss, l_glyph, l_writer, l_pair, w_logits
        params = [p for grp in opt.param_groups for p in grp["params"] if p.grad is not None]
        gn = torch.nn.utils.clip_grad_norm_(params, t.grad_clip)
        opt.step()
        sched.step()
        with torch.no_grad():
            vae_params_now = enc_params + dec_params
            torch._foreach_mul_(ema_params, t.ema_decay)
            torch._foreach_add_(ema_params, vae_params_now, alpha=1.0 - t.ema_decay)
        del x, glyph, writer, script

        if (t.recalibrate_interval > 0 and (t.use_glyph or t.use_writer)
                and step % t.recalibrate_interval == 0 and step < t.updates):
            calib = _calibration_batches(dataset, split["train_idx"], cfg, device)
            fresh = calibrate(model, calib, lpips_fn, cfg, allowed)
            if "glyph" in fresh:
                lambda_g = clamp_lambda(0.5 * lambda_g + 0.5 * float(fresh["glyph"]["lambda"]),
                                        t.weight_min, t.weight_max)
            if "writer" in fresh:
                lambda_w = clamp_lambda(0.5 * lambda_w + 0.5 * float(fresh["writer"]["lambda"]),
                                        t.weight_min, t.weight_max)
            calibration = {**(calibration or {}), "recalibration_step": step,
                           "lambda_g": lambda_g, "lambda_w": lambda_w, "fresh": fresh}
            log_line(f"[Recalib] step={step} lambda_g={lambda_g:.6f} lambda_w={lambda_w:.6f} "
                     f"fresh={json.dumps(fresh)}")

        if step % t.log_interval == 0 or step == start_step + 1:
            el = time.time() - t0
            vals = {k: float(v.detach().cpu()) for k, v in acc_stats.items()}
            lrs = [round(float(v), 8) for v in sched.get_last_lr()]
            rec = {"type": "train", "step": step, "rec": round(vals["rec"], 6),
                   "ink": round(vals["ink"], 6), "lpips": round(vals["lpips"], 6),
                   "edge": round(vals["edge"], 6), "kl_elem": round(vals["kl"], 6),
                   "glyph_ce": round(vals["glyph"], 6), "glyph_acc": round(vals["glyph_acc"], 6),
                   "writer_ce": round(vals["writer"], 6), "writer_acc": round(vals["writer_acc"], 6),
                   "pair": round(vals["pair"], 6),
                   "lambda_g": round(lambda_g, 6), "lambda_w": round(lambda_w, 6),
                   "ramp": round(ramp, 4),
                   "grad_norm": round(float(gn.detach().cpu()), 4), "lrs": lrs,
                   "elapsed_sec": round(el, 2),
                   "img_per_sec": round(t.effective_batch * steps_run / max(el, 1e-6), 2),
                   "eta_min": round((t.updates - step) * el / max(steps_run, 1) / 60.0, 1)}
            write_metric(rec)
            log_line(f"  [step {step:5d}/{t.updates}] rec={rec['rec']:.4f} ink={rec['ink']:.4f} "
                     f"lp={rec['lpips']:.4f} edge={rec['edge']:.4f} kl={rec['kl_elem']:.4f} "
                     f"gly={rec['glyph_ce']:.3f}/{rec['glyph_acc']:.3f} "
                     f"wri={rec['writer_ce']:.3f}/{rec['writer_acc']:.3f} pair={rec['pair']:.3f} "
                     f"gn={rec['grad_norm']:.2f} {rec['img_per_sec']:.1f} img/s eta={rec['eta_min']:.1f}min")

        if step % t.val_interval == 0 or step == t.updates:
            val = evaluate_val(model, dataset, val_indices, lpips_fn, cfg, allowed)
            write_metric({"type": "val", "step": step, **val})
            log_line(f"  [VAL {step:5d}] {json.dumps(val)}")

        if step % t.ckpt_interval == 0 or step == t.updates:
            save_state(last_path, step)
            export_snapshot(out_dir / "snapshots", model, ema_params, step, cfg,
                            {"lambda_g": lambda_g, "lambda_w": lambda_w})
            log_line(f"  [save] step={step} (+ EMA snapshot)")

    if step != t.updates:
        raise RuntimeError(f"training ended at step {step}, expected {t.updates}")
    wall = time.time() - t0
    summary = {"run_name": t.run_name, "status": "DONE", "config": asdict(cfg),
               "step": step, "lambda_g": lambda_g, "lambda_w": lambda_w,
               "calibration": calibration, "wall_sec": round(wall, 2),
               "wall_min": round(wall / 60.0, 2)}
    _atomic_write_json(summary, out_dir / "run_summary.json")
    log_line(f"[DONE] {t.run_name} wall={summary['wall_min']}min")


if __name__ == "__main__":
    main()
