"""Generate strictly Photo->3-Substyles teacher pool (no cross-painting conversion) and train 11.13M E-Core."""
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

from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from exp.v33_semantic_control.models import integrate_v33_trajectory
from exp.v35_final import build_pcore_startpoint
from exp.v35_final.common import load_pcore_v35
from src.model.student import build_student_model
from src.shanshui.train_ecore import _latent_loss_ecore
from src.shanshui_styles import STYLES, resolve_repo_path, validate_substyle_config
from src.train.core.checkpoint import atomic_torch_save
from src.train.core.duel import ProjectedMultiScaleD
from src.train.core.optim import update_ema
from src.train.core.training.data_sampling import MODE_PATTERN_2TIER, _compute_targets, _sample_strengths_and_targets
from src.train.core.training.duel_critic import _DuelPerceptualCritic
from src.utils.runtime import sanitize_cuda_env, seed_all


@torch.no_grad()
def build_substyle_teacher_pool(
    cfg: dict[str, Any],
    cache_path: Path,
    pcore_ckpt: Path,
    *,
    force: bool = False,
) -> Path:
    """Synthesize (hiC, hiS) ONLY for real_photo -> tid in {0, 1, 2} plus within-tid identity same pairs."""
    validate_substyle_config(cfg)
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
    a3_priors = {k: v.to(device).float() for k, v in cache["a3_priors"].items()}
    sh_bank = {k: v.to(device) for k, v in cache["shanshui_bank"].items()}

    tc = cfg["teacher"]
    n_ph = min(int(tc["max_real_photos"]), len(tr_ph["z"]))
    n_same_per = int(tc.get("max_same_per_style", 600))

    # Balanced same-style identity subset (NEVER painting[i] -> painting[j] for i != j)
    same_indices = []
    pa_tids = tr_pa["tid"].long()
    for tid_idx in range(len(STYLES)):
        pool_t = (pa_tids == tid_idx).nonzero(as_tuple=False).flatten()
        take = min(n_same_per, len(pool_t))
        same_indices.append(pool_t[:take])
    same_pick = torch.cat(same_indices, dim=0)
    n_same = len(same_pick)

    # Unified source table: [0..n_ph-1] real landscape photos; [n_ph..n_ph+n_same-1] paintings for identity
    src_z = torch.cat([tr_ph["z"][:n_ph], tr_pa["z"][same_pick]], 0)
    src_c64 = torch.cat([tr_ph["c64"][:n_ph], tr_pa["c64"][same_pick]], 0)
    src_q32 = torch.cat([tr_ph["q32"][:n_ph], tr_pa["q32"][same_pick]], 0)

    pcore, _ = load_pcore_v35(pcore_ckpt, device=device)
    bs = int(tc["batch_size"])
    steps = int(tc["steps"])
    hic_cfg, his_cfg = tc["hic"], tc["his"]

    eps_gen = torch.Generator().manual_seed(seed + 7)
    eps_cross = torch.randn((n_ph, 4, 64, 64), generator=eps_gen)

    cross_src, cross_tid, hi_c_list, hi_s_list = [], [], [], []
    t0 = time.monotonic()
    print(f"[Teacher] Synthesizing Photo -> {STYLES} for {n_ph} real landscape photos ({n_ph * 3} cross tasks)...", flush=True)

    for tid_idx, style in enumerate(STYLES):
        s_t0 = time.monotonic()
        for st in range(0, n_ph, bs):
            sl = slice(st, min(n_ph, st + bs))
            zb = tr_ph["z"][sl].to(device).float()
            yb = tr_ph["y16"][sl].to(device).float()
            qb = tr_ph["q32"][sl].to(device).float()
            cgb = tr_ph["cg"][sl].to(device).float()
            ep = eps_cross[sl].to(device).float()
            tb = torch.full((len(zb),), tid_idx, dtype=torch.long, device=device)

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
        cross_src.append(torch.arange(n_ph, dtype=torch.long))
        cross_tid.append(torch.full((n_ph,), tid_idx, dtype=torch.long))
        print(f"    style={style} (tid={tid_idx}) synthesized {n_ph} pairs in {time.monotonic() - s_t0:.1f}s", flush=True)

    cross_src_t = torch.cat(cross_src, 0)
    cross_tid_t = torch.cat(cross_tid, 0)
    same_src_t = torch.arange(n_ph, n_ph + n_same, dtype=torch.long)
    same_tid_t = pa_tids[same_pick].long()
    hi_same = tr_pa["z"][same_pick].half().cpu()

    # Invariant check: ALL cross tasks originate strictly from real photos [0..n_ph-1]
    assert int(cross_src_t.max()) < n_ph and int(cross_src_t.min()) >= 0

    pairs = {
        "styles": list(STYLES),
        "n_photos": n_ph,
        "src_z": src_z,
        "src_c64": src_c64,
        "src_q32": src_q32,
        "src": torch.cat([cross_src_t, same_src_t], 0),
        "tid": torch.cat([cross_tid_t, same_tid_t], 0),
        "same": torch.cat([torch.zeros(len(cross_src_t), dtype=torch.bool), torch.ones(n_same, dtype=torch.bool)], 0),
        "hiC": torch.cat(hi_c_list + [hi_same], 0),
        "hiS": torch.cat(hi_s_list + [hi_same], 0),
    }
    atomic_torch_save(pool_path, pairs)
    del pcore
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher] Saved {pool_path} ({len(cross_src_t)} photo->substyle cross + {n_same} same) in {time.monotonic() - t0:.1f}s", flush=True)
    return pool_path


def _sample_balanced_duel_batch(
    same_by_tid: list[torch.Tensor],
    cross_by_tid: list[torch.Tensor],
    step: int,
    eff_batch: int,
    pixel_micro: int,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """20% same-style identity + 80% photo->substyle cross, balanced 1:1:1 across tid in {0, 1, 2}."""
    prev_same, next_same = ((step - 1) * eff_batch) // 5, (step * eff_batch) // 5
    n_same = next_same - prev_same
    n_cross = eff_batch - n_same
    n_cls = len(STYLES)

    def _pick_bal(pools: list[torch.Tensor], total: int) -> torch.Tensor:
        base, rem = total // n_cls, total % n_cls
        offset = step % n_cls
        parts = []
        for c in range(n_cls):
            tid_c = (c + offset) % n_cls
            k = base + (1 if c < rem else 0)
            if k > 0:
                p = pools[tid_c]
                parts.append(p[torch.randint(len(p), (k,), generator=gen)])
        return torch.cat(parts, 0)

    ci = _pick_bal(cross_by_tid, n_cross)
    si = _pick_bal(same_by_tid, n_same)

    prev_cross = (step - 1) * eff_batch - prev_same
    modes_b = MODE_PATTERN_2TIER[torch.arange(prev_cross, prev_cross + n_cross) % len(MODE_PATTERN_2TIER)]
    modes_b = modes_b[torch.randperm(n_cross, generator=gen)]
    cross_l, cross_tc = _sample_strengths_and_targets(modes_b, n_cross, gen, "2tier")

    same_l = torch.rand(n_same, generator=gen)
    same_tc = torch.zeros(n_same, dtype=torch.long)

    all_idx = torch.cat((ci, si))
    all_l = torch.cat((cross_l, same_l))
    all_tc = torch.cat((cross_tc, same_tc))
    is_cross = torch.cat((torch.ones(n_cross, dtype=torch.bool), torch.zeros(n_same, dtype=torch.bool)))

    perm = torch.randperm(eff_batch, generator=gen)
    pix_cands = perm[is_cross[perm]][:pixel_micro]
    rest = perm[~torch.isin(perm, pix_cands)]
    order = torch.cat((pix_cands, rest))
    return all_idx[order], all_l[order], all_tc[order]


def train_substyle_ecore(
    cfg: dict[str, Any],
    cache_path: Path,
    pool_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Train 11.13M UnifiedHybridUNet from scratch on Photo->3-Substyle teacher pairs."""
    validate_substyle_config(cfg)
    out_dir = resolve_repo_path(cfg["output_dir"]) / "ecore"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "ecore_substyles_final.pt"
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
    pair_tid = pairs["tid"].long()
    pair_same = pairs["same"].bool()
    cross_by_tid = [((~pair_same) & (pair_tid == t)).nonzero(as_tuple=False).flatten() for t in range(len(STYLES))]
    same_by_tid = [(pair_same & (pair_tid == t)).nonzero(as_tuple=False).flatten() for t in range(len(STYLES))]
    cross_all = (~pair_same).nonzero(as_tuple=False).flatten()
    critic.set_moment_scale(pairs["hiS"][cross_all[::max(1, len(cross_all) // 48)][:48]])

    model = build_student_model("unet", raw_stats.shape[-1], device=device)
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
    print(
        f"[E-Core] Training {updates} updates from SCRATCH (batch={eff_batch}, micro={micro}, "
        f"patch_swd_off={disable_patch_swd}, cross_per_tid={[len(x) for x in cross_by_tid]})",
        flush=True,
    )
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

        all_idx, all_l, all_tc = _sample_balanced_duel_batch(same_by_tid, cross_by_tid, step, eff_batch, pixel_micro, gen)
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
                "step": step, "lat": round(tot_lat, 4), "pix": round(tot_pix, 4),
                "adv": round(tot_adv, 4), "d_loss": round(d_val, 4),
                "gn": round(gn, 3), "elapsed_s": round(elapsed, 1), "vram_gb": round(vram_gb, 3),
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
                {"ema": ema.state_dict(), "raw_stats": raw_stats.cpu(), "priors": {k: v.cpu() for k, v in priors.items()}, "arch": "unet", "step": step, "styles": list(STYLES)},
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
            "styles": list(STYLES),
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
