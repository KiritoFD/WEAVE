"""Generate Shan-shui teacher endpoints from trained P-Core and train 11.13M E-Core (Patch-SWD-off)."""
from __future__ import annotations

import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from exp.v19.aniso_teacher import latent_lcn_cost
from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from exp.v33_semantic_control.models import integrate_v33_trajectory
from exp.v35_final import build_pcore_startpoint
from exp.v35_final.common import load_pcore_v35
from src.model.student import build_student_model
from src.shanshui import resolve_repo_path
from src.train.core.checkpoint import atomic_torch_save
from src.train.core.duel import ProjectedMultiScaleD
from src.train.core.optim import update_ema
from src.train.core.training.data_sampling import _compute_targets, _sample_duel_batch
from src.train.core.training.duel_critic import _DuelPerceptualCritic
from src.utils.runtime import sanitize_cuda_env, seed_all
from src.utils.structure import dwt2_haar


@torch.no_grad()
def build_shanshui_teacher_pool(
    cfg: dict[str, Any],
    cache_path: Path,
    pcore_ckpt: Path,
    *,
    force: bool = False,
) -> Path:
    """Use trained Shan-shui P-Core to synthesize consistent (hiC, hiS) endpoints on real landscape photos."""
    out_dir = resolve_repo_path(cfg["output_dir"]) / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = out_dir / "teacher_pool.pt"
    if pool_path.is_file() and not force:
        print(f"[Teacher] Reusing {pool_path}", flush=True)
        return pool_path

    sanitize_cuda_env()
    seed = int(cfg["seed"]) + 400
    seed_all(seed)
    device = str(cfg.get("device", "cuda:0"))
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr_ph = cache["train_photo"]
    tr_pa = cache["train_paint"]
    tid_slot = int(cache["tid_slot"])
    a3_priors = {k: v.to(device).float() for k, v in cache["a3_priors"].items()}
    sh_bank = {k: v.to(device) for k, v in cache["shanshui_bank"].items()}

    tc = cfg["teacher"]
    n_ph = min(int(tc["max_real_photos"]), len(tr_ph["z"]))
    n_pa_same = min(int(tc.get("max_same_paintings", 600)), len(tr_pa["z"]))

    # Unified source table: [0..n_ph-1] real landscape photos (cross), [n_ph..n_ph+n_pa_same-1] real Shan-shui (same)
    src_z = torch.cat([tr_ph["z"][:n_ph], tr_pa["z"][:n_pa_same]], 0)
    src_c64 = torch.cat([tr_ph["c64"][:n_ph], tr_pa["c64"][:n_pa_same]], 0)
    src_q32 = torch.cat([tr_ph["q32"][:n_ph], tr_pa["q32"][:n_pa_same]], 0)

    pcore, _ = load_pcore_v35(pcore_ckpt, device=device)
    bs = int(tc["batch_size"])
    steps = int(tc["steps"])
    hic_cfg, his_cfg = tc["hic"], tc["his"]

    eps_gen = torch.Generator().manual_seed(seed + 7)
    eps_cross = torch.randn((n_ph, 4, 64, 64), generator=eps_gen)
    hi_c_list, hi_s_list = [], []
    t0 = time.monotonic()

    print(f"[Teacher] Generating hiC & hiS for {n_ph} real landscape photos using {pcore_ckpt.name}...", flush=True)
    for st in range(0, n_ph, bs):
        sl = slice(st, min(n_ph, st + bs))
        zb = tr_ph["z"][sl].to(device).float()
        yb = tr_ph["y16"][sl].to(device).float()
        qb = tr_ph["q32"][sl].to(device).float()
        cgb = tr_ph["cg"][sl].to(device).float()
        ep = eps_cross[sl].to(device).float()
        tb = torch.full((len(zb),), tid_slot, dtype=torch.long, device=device)

        z_start = build_pcore_startpoint(zb, tb, a3_priors, alpha_y=1.0, alpha_c=1.0)
        u_st = match_cnx_k8_submode(cgb, tb, sh_bank)

        zc = integrate_v33_trajectory(
            pcore, z_start, ep, yb, qb, tb, u_st,
            tau0=float(hic_cfg["tau0"]), steps=steps,
            ws=float(hic_cfg["ws"]), wc=float(hic_cfg["wc"]), wsp=float(hic_cfg["wsp"]),
            rescale_phi=float(hic_cfg["rescale_phi"]), gamma=float(hic_cfg["gamma"]),
            lscale=float(hic_cfg["lscale"]), solver="dpm2m",
        )
        zs = integrate_v33_trajectory(
            pcore, z_start, ep, yb, qb, tb, u_st,
            tau0=float(his_cfg["tau0"]), steps=steps,
            ws=float(his_cfg["ws"]), wc=float(his_cfg["wc"]), wsp=float(his_cfg["wsp"]),
            rescale_phi=float(his_cfg["rescale_phi"]), gamma=float(his_cfg["gamma"]),
            lscale=float(his_cfg["lscale"]), solver="dpm2m",
        )
        hi_c_list.append(zc.half().cpu())
        hi_s_list.append(zs.half().cpu())
        if (st // bs) % 10 == 0:
            print(f"    synthesized {min(st + bs, n_ph)}/{n_ph} ({time.monotonic() - t0:.1f}s)", flush=True)

    hi_c_cross = torch.cat(hi_c_list, 0)
    hi_s_cross = torch.cat(hi_s_list, 0)
    hi_same = tr_pa["z"][:n_pa_same].half().cpu()

    n_total = n_ph + n_pa_same
    pairs = {
        "src_z": src_z,
        "src_c64": src_c64,
        "src_q32": src_q32,
        "src": torch.arange(n_total, dtype=torch.long),
        "tid": torch.full((n_total,), tid_slot, dtype=torch.long),
        "same": torch.cat([torch.zeros(n_ph, dtype=torch.bool), torch.ones(n_pa_same, dtype=torch.bool)], 0),
        "hiC": torch.cat([hi_c_cross, hi_same], 0),
        "hiS": torch.cat([hi_s_cross, hi_same], 0),
    }
    atomic_torch_save(pool_path, pairs)
    del pcore
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher] Saved {pool_path} ({n_ph} cross + {n_pa_same} same) in {time.monotonic() - t0:.1f}s", flush=True)
    return pool_path


def _relaxed_l1_weight(levels: torch.Tensor, min_weight: float = 0.14) -> torch.Tensor:
    frac = ((0.75 - levels) / 0.35).clamp(0.0, 1.0)
    return min_weight + (1.0 - min_weight) * frac


def _latent_loss_ecore(pred: torch.Tensor, tgt: torch.Tensor, lv: torch.Tensor, same_m: torch.Tensor) -> torch.Tensor:
    l1_ps = F.smooth_l1_loss(pred, tgt, beta=0.06, reduction="none").mean(dim=(1, 2, 3))
    l1_w = torch.where(same_m, torch.ones_like(lv), _relaxed_l1_weight(lv, min_weight=0.14))
    fp, ft = dwt2_haar(pred), dwt2_haar(tgt)
    bands = sum(w * F.l1_loss(a, b) for w, a, b in zip((1.0, 1.0, 0.5), fp[1:], ft[1:]))
    return (l1_ps * l1_w).mean() + 0.20 * bands


def train_shanshui_ecore(
    cfg: dict[str, Any],
    cache_path: Path,
    pool_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Train 11.13M UnifiedHybridUNet on real photo -> Shan-shui pairs with Patch-SWD disabled."""
    out_dir = resolve_repo_path(cfg["output_dir"]) / "ecore"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "ecore_shanshui_final.pt"
    if final_path.is_file() and not force:
        print(f"[E-Core] Reusing {final_path}", flush=True)
        return final_path

    sanitize_cuda_env()
    seed = int(cfg["seed"]) + 500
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
    pairs = torch.load(pool_path, map_location="cpu", weights_only=False)
    raw_stats = cache["raw_stats"].to(device).float()
    priors = {k: v.to(device).float() for k, v in cache["ec_priors"].items()}
    luma_proj = {k: v.to(device).float() for k, v in cache["luma_proj"].items()}
    tid_slot = int(cache["tid_slot"])

    ec = cfg["e"]
    updates = int(ec["updates"])
    eff_batch = int(ec["batch_size"])
    micro = int(ec["micro"])
    pixel_micro = int(ec["pixel_micro"])
    disable_patch_swd = bool(ec["disable_patch_swd"])

    critic = _DuelPerceptualCritic(
        luma_proj,
        device=device,
        s10_path=resolve_repo_path(cfg["assets"]["s10"]),
        share_frozen_features=True,
        disable_patch_swd=disable_patch_swd,
        disable_moment_matching=False,
        disable_gss=False,
        include_vgg_discriminator=True,
        include_cnx_discriminator=True,
        include_pixel_vgg=True,
        disable_lcn=False,
        precision="bfloat16",
        luma_projection=luma_proj,
    )
    cross_ids = (~pairs["same"]).nonzero().flatten()
    same_ids = pairs["same"].nonzero().flatten()
    critic.set_moment_scale(pairs["hiS"][cross_ids[::max(1, len(cross_ids) // 48)][:48]])

    model = build_student_model("unet", raw_stats.shape[-1], device=device)
    from_scratch = bool(ec.get("from_scratch", False))
    if not from_scratch:
        warm_p = resolve_repo_path(ec["warmstart_ckpt"])
        warm_ck = torch.load(warm_p, map_location="cpu", weights_only=False)
        model.load_state_dict(warm_ck["ema"], strict=True)
        del warm_ck
    model.train().requires_grad_(True)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    disc = ProjectedMultiScaleD(seed=seed + 303, include_vgg=True, include_cnx=True).to(device)

    lr_g, lr_d = float(ec["lr"]), float(ec["discriminator_lr"])
    opt_g = torch.optim.AdamW(model.parameters(), lr=lr_g, betas=tuple(ec["betas"]), weight_decay=float(ec["weight_decay"]), fused=True)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=tuple(ec["discriminator_betas"]), weight_decay=float(ec["discriminator_weight_decay"]), fused=True)

    warmup = int(ec["warmup_steps"])
    min_lr_ratio = float(ec["min_lr_ratio"])
    ema_decay = float(ec["ema_decay"])
    grad_clip = float(ec["grad_clip"])
    d_clip = float(ec["discriminator_grad_clip"])
    pixel_w = float(ec["pixel_weight"])
    adv_w_max = float(ec["adversarial_weight"])
    adv_start = int(ec["adversarial_start"])
    adv_ramp = int(ec["adversarial_ramp"])
    ckpt_every = int(ec["checkpoint_interval"])

    gen = torch.Generator().manual_seed(seed + 33)
    src_z, src_c64, src_q32 = pairs["src_z"], pairs["src_c64"], pairs["src_q32"]
    print(f"[E-Core] Training {updates} updates (batch={eff_batch}, micro={micro}, patch_swd_off={disable_patch_swd}, from_scratch={from_scratch})", flush=True)
    logs = []
    t0 = time.monotonic()

    for step in range(1, updates + 1):
        if step <= warmup:
            lr_mult = step / max(1, warmup)
        else:
            frac = float(step - warmup) / float(max(1, updates - warmup))
            lr_mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g * lr_mult
        for pg in opt_d.param_groups:
            pg["lr"] = lr_d * lr_mult

        all_idx, all_l, all_tc = _sample_duel_batch(pairs, same_ids, cross_ids, step, eff_batch, pixel_micro, gen)
        opt_g.zero_grad(set_to_none=True)
        tot_lat = tot_pix = tot_adv = 0.0
        cached_real_rgb = cached_fake_rgb = cached_tid = cached_ramp = None

        for st in range(0, eff_batch, micro):
            stop = min(eff_batch, st + micro)
            bi = all_idx[st:stop]
            b_l = all_l[st:stop].to(device)
            b_tc = all_tc[st:stop].to(device)
            si = pairs["src"][bi]
            zs = src_z[si].to(device).float()
            c64b = src_c64[si].to(device).float()
            q32b = src_q32[si].to(device).float()
            tidb = pairs["tid"][bi].to(device)
            same_m = pairs["same"][bi].to(device)
            hi_c = pairs["hiC"][bi].to(device).float()
            hi_s = pairs["hiS"][bi].to(device).float()
            tgt = _compute_targets(zs, hi_c, None, hi_s, b_l, b_tc, "2tier")
            tgt = torch.where(same_m[:, None, None, None], zs, tgt)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(zs, c64b, q32b, tidb, b_l, raw_stats, priors, noise=torch.randn_like(zs))
            l_lat = _latent_loss_ecore(pred, tgt, b_l, same_m)
            w_slice = (stop - st) / float(eff_batch)

            if st == 0:
                sl_p = slice(0, pixel_micro)
                sw = torch.where(b_l[sl_p] > 0.6, torch.full_like(b_l[sl_p], 1.8), torch.ones_like(b_l[sl_p]))
                l_pix, rgb_p, rgb_r, _ = critic.compute_pixel_and_struct(
                    pred[sl_p], tgt[sl_p], zs[sl_p], same_m[sl_p], b_l[sl_p], (),
                    sample_weights=sw, w_gss=1.6, w_lcn=1.8,
                    return_real_rgb=True, disable_patch_swd=disable_patch_swd,
                )
                ramp = ((b_l[sl_p] - 0.35) / 0.40).clamp(0.0, 1.0) * (~same_m[sl_p]).float()
                adv_w = adv_w_max * max(0.0, min(1.0, (step - adv_start) / max(1, adv_ramp)))
                if adv_w > 0.0:
                    for p in disc.parameters():
                        p.requires_grad_(False)
                    d_fake = disc(critic.extract_d_feats(rgb_p), tidb[sl_p])
                    for p in disc.parameters():
                        p.requires_grad_(True)
                    l_adv = -(ramp * d_fake).mean()
                    tot_adv = float(l_adv.detach())
                else:
                    l_adv = torch.zeros((), device=device)
                (w_slice * l_lat + pixel_w * l_pix + adv_w * l_adv).backward()
                tot_pix = float((pixel_w * l_pix).detach())
                cached_real_rgb, cached_fake_rgb = rgb_r.detach(), rgb_p.detach()
                cached_tid, cached_ramp = tidb[sl_p].detach(), ramp.detach()
            else:
                (w_slice * l_lat).backward()
            tot_lat += float((w_slice * l_lat).detach())

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        opt_g.step()
        update_ema(ema, model, ema_decay)

        opt_d.zero_grad(set_to_none=True)
        d_val = 0.0
        if cached_ramp is not None and float(cached_ramp.sum().item()) > 0.0:
            d_real = disc(critic.extract_d_feats(cached_real_rgb), cached_tid)
            d_fk = disc(critic.extract_d_feats(cached_fake_rgb), cached_tid)
            l_d = (cached_ramp * (F.relu(1.0 - d_real) + F.relu(1.0 + d_fk))).mean()
            l_d.backward()
            for p in model.parameters():
                p.grad = None
            torch.nn.utils.clip_grad_norm_(disc.parameters(), d_clip)
            opt_d.step()
            d_val = float(l_d.detach())

        if step == 1 or step % 100 == 0 or step == updates:
            elapsed = time.monotonic() - t0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            row = {
                "step": step,
                "lat": round(tot_lat, 4),
                "pix": round(tot_pix, 4),
                "adv": round(tot_adv, 4),
                "d_loss": round(d_val, 4),
                "gn": round(gn, 3),
                "elapsed_s": round(elapsed, 1),
                "vram_gb": round(vram_gb, 3),
            }
            logs.append(row)
            print(
                f"  [E] {step:4d}/{updates} lat={tot_lat:.4f} pix={tot_pix:.4f} d={d_val:.4f} "
                f"vram={vram_gb:.2f}G ({elapsed:.1f}s)",
                flush=True,
            )

        if ckpt_every > 0 and step % ckpt_every == 0 and step < updates:
            atomic_torch_save(
                out_dir / f"ecore_step_{step:04d}.pt",
                {"ema": ema.state_dict(), "raw_stats": raw_stats.cpu(), "priors": {k: v.cpu() for k, v in priors.items()}, "arch": "unet", "step": step, "tid_slot": tid_slot},
            )

    train_min = (time.monotonic() - t0) / 60.0
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    atomic_torch_save(
        final_path,
        {
            "ema": ema.state_dict(),
            "raw_stats": raw_stats.cpu(),
            "priors": {k: v.cpu() for k, v in priors.items()},
            "arch": "unet",
            "step": updates,
            "tid_slot": tid_slot,
            "train_min": round(train_min, 2),
            "peak_vram_gb": round(peak_vram, 3),
            "disable_patch_swd": disable_patch_swd,
        },
    )
    (out_dir / "ecore_report.json").write_text(
        json.dumps({"train_min": round(train_min, 2), "peak_vram_gb": round(peak_vram, 3), "logs": logs}, indent=2),
        encoding="utf-8",
    )
    del model, ema, disc, opt_g, opt_d, critic
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[E-Core] Done in {train_min:.2f} min, peak={peak_vram:.2f} GB -> {final_path}", flush=True)
    return final_path
