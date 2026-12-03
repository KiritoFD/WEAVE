"""Train 3-substyle Shan-shui P-Core (44.54M PCoreSLFUNet) from scratch with balanced tid sampling."""
from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from src.model.p_core import PCoreSLFUNet
from src.shanshui_styles import STYLES, resolve_repo_path, validate_substyle_config
from src.train.core.checkpoint import atomic_torch_save
from src.train.core.support.pcore_helpers import _HighTEndpointSWDCritic, _blur_or_drop_y16
from src.train.core.training.p_step import run_pcore_train_step
from src.utils.runtime import sanitize_cuda_env, seed_all


def _sample_balanced_indices(style_pools: list[torch.Tensor], batch_size: int, gen: torch.Generator) -> torch.Tensor:
    """Sample 1:1:1 class-balanced indices across tid in {0, 1, 2}."""
    n_cls = len(style_pools)
    base = batch_size // n_cls
    rem = batch_size % n_cls
    parts = []
    for c_idx, pool in enumerate(style_pools):
        k = base + (1 if c_idx < rem else 0)
        sel = torch.randint(0, len(pool), (k,), generator=gen)
        parts.append(pool[sel])
    cat = torch.cat(parts, dim=0)
    return cat[torch.randperm(len(cat), generator=gen)]


def train_substyle_pcore(cfg: dict[str, Any], cache_path: Path, *, force: bool = False) -> Path:
    """Train 44.54M P-Core from scratch on (ink_wash, light_crimson, blue_green) without cross-style mixing."""
    validate_substyle_config(cfg)
    out_dir = resolve_repo_path(cfg["output_dir"]) / "pcore"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "pcore_substyles_final.pt"
    if final_path.is_file() and not force:
        print(f"[P-Core] Reusing {final_path}", flush=True)
        return final_path

    sanitize_cuda_env()
    seed = int(cfg["seed"]) + 200
    seed_all(seed)
    device = str(cfg.get("device", "cuda:0"))
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if str(device).startswith("cuda"):
        torch.cuda.set_device(device)
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr = cache["train_paint"]
    z1_all = tr["z"].float()
    y16_all = tr["y16"].float()
    y16_px_all = tr["y16_proxy"].float()
    q32_all = tr["q32"].float()
    norm_417_all = tr["norm_417"].float()
    tid_all = tr["tid"].long()
    sub_raw = cache["shanshui_bank"]["sub_raw417"].float()
    w_luma = cache["luma_proj"]["w"].to(device).float()
    b_luma = cache["luma_proj"]["b"].to(device).float()

    style_pools = [(tid_all == tid_idx).nonzero(as_tuple=False).flatten() for tid_idx in range(len(STYLES))]
    for tid_idx, style in enumerate(STYLES):
        if len(style_pools[tid_idx]) == 0:
            raise RuntimeError(f"Empty training pool for tid={tid_idx} ({style})")

    pc = cfg["p"]
    updates = int(pc["updates"])
    batch_size = int(pc["batch_size"])
    micro = int(pc["micro"])
    accum = batch_size // micro
    if batch_size % micro != 0:
        raise ValueError(f"P batch_size {batch_size} must be divisible by micro {micro}")

    model_cfg = {"base_dim": 144, "u_dim": 417, "cond_dim": 320}
    model = PCoreSLFUNet(
        base_dim=int(model_cfg["base_dim"]),
        u_dim=int(model_cfg["u_dim"]),
        cond_dim=int(model_cfg["cond_dim"]),
        use_gamma=True,
        normalize_u=True,
    ).to(device)
    model.train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params_list = list(model.parameters())
    opt = torch.optim.AdamW(
        params_list,
        lr=float(pc["lr"]),
        betas=tuple(pc["betas"]),
        weight_decay=float(pc["weight_decay"]),
        fused=True,
    )

    lr_peak = float(pc["lr"])
    lr_min = float(pc["min_lr"])
    warmup = int(pc["warmup_steps"])
    ema_decay = float(pc["ema_decay"])
    grad_clip = float(pc["grad_clip"])
    pool_c_ratio = float(pc["pool_c_ratio"])
    disable_swd = bool(pc["disable_s10_swd"])
    y16_full_batch = bool(pc["y16_full_batch"])
    ckpt_every = int(pc["checkpoint_interval"])
    swd_period = int(pc.get("swd_period", 2))
    swd_sample_micro = int(pc.get("swd_sample_micro", 6))
    swd_micro = int(pc.get("swd_micro", 2))
    swd_min_tau = float(pc.get("swd_min_tau", 0.60))
    pixel_cap_ratio = float(pc.get("pixel_cap_ratio", 0.25))
    swd_policy = str(pc.get("swd_policy", "stratified6"))

    swd_critic = (
        None
        if disable_swd
        else _HighTEndpointSWDCritic(
            device=device,
            s10_path=resolve_repo_path(cfg["assets"]["s10"]),
            need_decoder=True,
        )
    )
    if swd_critic is not None:
        swd_critic.set_moment_scale(torch.cat([z1_all[p[:10]] for p in style_pools], dim=0))

    pool_counts = {STYLES[i]: int(len(style_pools[i])) for i in range(len(STYLES))}
    print(
        f"[P-Core] Training {updates} updates from SCRATCH (batch={batch_size}, micro={micro}x{accum}, "
        f"disable_s10_swd={disable_swd}, balanced_pools={pool_counts})",
        flush=True,
    )
    gen = torch.Generator().manual_seed(seed + 11)
    logs = []
    t0 = time.monotonic()

    for step in range(1, updates + 1):
        if step <= warmup:
            lr_now = lr_peak * (step / max(1, warmup))
        else:
            frac = (step - warmup) / float(max(1, updates - warmup))
            lr_now = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        pick = _sample_balanced_indices(style_pools, batch_size, gen)
        z1_b = z1_all[pick].to(device)
        tid_b = tid_all[pick].to(device)
        use_px = torch.rand(batch_size, generator=gen) < pool_c_ratio
        y16_b = torch.where(use_px.view(batch_size, 1, 1, 1), y16_px_all[pick], y16_all[pick]).to(device)
        q_b = q32_all[pick].to(device)
        q_aug = q_b + 0.06 * torch.randn_like(q_b)
        q_aug = q_aug - q_aug.mean(dim=(2, 3), keepdim=True)

        # Strict within-tid submode conditioning
        u_ex = norm_417_all[pick].to(device)
        sub_pick = torch.randint(0, 8, (batch_size,), generator=gen)
        u_sub = sub_raw[tid_b.cpu(), sub_pick].to(device)
        u_in = torch.where((torch.rand(batch_size, device=device) < 0.75).unsqueeze(1), u_ex, u_sub)

        eps = torch.randn_like(z1_b)
        tau = torch.rand(batch_size, device=device)
        zt = (1.0 - tau.view(-1, 1, 1, 1)) * eps + tau.view(-1, 1, 1, 1) * z1_b
        target_v = z1_b - eps

        y16_aug, y16_clean = _blur_or_drop_y16(y16_b, 0.40)
        ds = torch.rand(batch_size, device=device) < 0.15
        dc = torch.rand(batch_size, device=device) < 0.30
        lscale = torch.where(dc, torch.zeros(batch_size, device=device), 0.25 + 0.75 * torch.rand(batch_size, device=device))
        gamma_b = torch.where(
            torch.rand(batch_size, device=device) < 0.40,
            torch.ones(batch_size, device=device),
            0.15 + 0.85 * torch.rand(batch_size, device=device),
        )

        ph, st, px_l, gn = run_pcore_train_step(
            model=model, opt=opt, ema=ema, params_list=params_list, swd_critic=swd_critic,
            w_luma=w_luma, b_luma=b_luma, z1=z1_b, zt=zt, target_v=target_v,
            y16=y16_b, y16_aug=y16_aug, y16_clean_m=y16_clean, q16_aug=q_aug,
            tid=tid_b, u_in=u_in, tau=tau, ds=ds, dc=dc, lscale=lscale, gamma_b=gamma_b,
            micro=micro, accum=accum, swd_micro=swd_micro, step=step, seed_base=seed,
            r4_active=True, r4_y16_full_batch=y16_full_batch, r4_ema_decay=ema_decay,
            r4_swd_policy=swd_policy, r4_pixel_cap_ratio=pixel_cap_ratio,
            r4_swd_min_tau=swd_min_tau, r4_swd_sample_micro=swd_sample_micro, r4_swd_period=swd_period,
            disable_s10_swd=disable_swd, grad_clip=grad_clip, compute_dtype="bf16", device=device,
        )

        if step == 1 or step % 100 == 0 or step == updates:
            elapsed = time.monotonic() - t0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            row = {
                "step": step,
                "phuber": round(ph, 4),
                "y16": round(st, 4),
                "pix_swd": round(px_l, 4),
                "gn": round(gn, 3),
                "lr": round(lr_now, 7),
                "elapsed_s": round(elapsed, 1),
                "vram_gb": round(vram_gb, 3),
            }
            logs.append(row)
            print(
                f"  [P] {step:4d}/{updates} phuber={ph:.4f} y16={st:.4f} swd={px_l:.4f} gn={gn:.2f} "
                f"vram={vram_gb:.2f}G ({elapsed:.1f}s)",
                flush=True,
            )

        if ckpt_every > 0 and step % ckpt_every == 0 and step < updates:
            atomic_torch_save(
                out_dir / f"pcore_step_{step:04d}.pt",
                {"ema": ema.state_dict(), "cfg": model_cfg, "step": step, "styles": list(STYLES)},
            )

    train_min = (time.monotonic() - t0) / 60.0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    atomic_torch_save(
        final_path,
        {
            "ema": ema.state_dict(),
            "cfg": model_cfg,
            "step": updates,
            "styles": list(STYLES),
            "train_min": round(train_min, 2),
            "peak_vram_gb": round(peak_vram, 3),
            "disable_s10_swd": disable_swd,
        },
    )
    (out_dir / "pcore_report.json").write_text(
        json.dumps({"train_min": round(train_min, 2), "peak_vram_gb": round(peak_vram, 3), "logs": logs}, indent=2),
        encoding="utf-8",
    )
    del model, ema, opt
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[P-Core] Done in {train_min:.2f} min, peak={peak_vram:.2f} GB -> {final_path}", flush=True)
    return final_path
