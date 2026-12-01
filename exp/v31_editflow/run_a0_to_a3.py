"""V31 Experiment Suite (A0, A1, A2, A3):
- A0: Restore phuber_delta=0.05 + global haar_signature + 5-style Pool C (pure data isolation).
- A1: Anchor-to-Target Editing Flow (a=(1-tau0)*eps + tau0*z_E -> z_gt, condition=(u, tau0)).
- A2: A1 + RCSM Region-Conditioned Style Modulation (+ matched / random / global_avg causal controls).
- A3: Regional Correction Direction Distillation (R_phi predicting -dL_regional/dz_t, applied as v + alpha*R_phi).
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import coarse_y16_lcn, project_latent_y16_lcn
from exp.v20.submode_patchswd import MultiScalePatchSWDExtractor, sliced_wasserstein_1d
from exp.v27_single.bare_q32 import load_cache
from exp.v27_single.train_prism1plus import haar_signature
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import (
    ECORE_CKPT,
    RawWriterV29,
    assert_vram_budget,
    atomic_save,
)
from exp.v29_biglittle.pcore_model import match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase1_train import _HighTEndpointSWDCritic, _build_style_counts, _pseudo_huber_velocity
from exp.v29_biglittle.phase2_tune import default_knob_schedule
from exp.v30_decoupled.p12_train import _edge_stats_maps, _gather_chw, _sample_region_indices
from exp.v31_editflow import OUT, SEED_V31
from exp.v31_editflow.data_5style import (
    build_or_load_5style_pool_c,
    build_or_load_rcsm_region_bank,
    extract_patch16_style_stats,
)
from exp.v31_editflow.models import EditFlowPCoreUNet, RegionalCorrectionNet
from src.eval.metrics import paired_cluster_ci
from src.eval.runner import run_measure_subprocess
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


@torch.no_grad()
def integrate_v31_trajectory(
    model: EditFlowPCoreUNet,
    ze: torch.Tensor | None,
    eps: torch.Tensor,
    y16: torch.Tensor,
    q32: torch.Tensor,
    tid: torch.Tensor,
    u_style: torch.Tensor,
    *,
    tau0: float,
    ws: float,
    wc: float,
    wsp: float,
    rescale_phi: float = 0.0,
    gamma: float = 1.0,
    lscale: float = 0.92,
    steps: int = 6,
    solver: str = "dpm2m",
    k_proto: torch.Tensor | None = None,
    m_proto: torch.Tensor | None = None,
    rcsm_mode: str = "matched",
    rnet: RegionalCorrectionNet | None = None,
    alpha_corr: float = 0.0,
) -> torch.Tensor:
    """DPM-2M / RK2 integrator supporting both generative flow (tau) and Anchor-to-Target editing flow (u, tau0)."""
    dev = eps.device
    B = len(eps)
    tau_v = torch.zeros(B, device=dev) if (tau0 <= 0.0 or ze is None) else torch.full((B,), float(tau0), device=dev)
    z = eps.clone() if (tau0 <= 0.0 or ze is None) else ((1.0 - tau0) * eps + tau0 * ze)

    f0 = torch.zeros(B, dtype=torch.bool, device=dev)
    f1 = torch.ones(B, dtype=torch.bool, device=dev)
    ls = torch.full((B,), float(lscale), device=dev)
    ls0 = torch.zeros(B, device=dev)
    g_t = torch.full((B,), float(gamma), device=dev) if model.use_gamma else None

    y4 = y16.repeat(4, 1, 1, 1)
    q4 = q32.repeat(4, 1, 1, 1)
    s4 = tid.repeat(4)
    u4 = u_style.repeat(4, 1)
    ds4 = torch.cat([f0, f0, f1, f1], 0)
    dc4 = torch.cat([f0, f1, f0, f1], 0)
    lsc4 = torch.cat([ls, ls0, ls, ls0], 0)
    g4 = g_t.repeat(4) if g_t is not None else None
    tau0_4 = tau_v.repeat(4)
    kp4 = k_proto.repeat(4, 1, 1) if k_proto is not None else None
    mp4 = m_proto.repeat(4, 1, 1) if m_proto is not None else None

    def _vel(zz: torch.Tensor, prog: float) -> torch.Tensor:
        t_in = (torch.full((B,), float(prog), device=dev) if model.edit_flow
                else (tau_v + prog * (1.0 - tau_v)))
        with bf16_autocast(str(dev)):
            v_sc, v_s0, v_0c, v_00 = model(
                zz.repeat(4, 1, 1, 1), y4, q4, s4, u4, t_in.repeat(4),
                tau0=tau0_4, k_proto=kp4, m_proto=mp4, rcsm_mode=rcsm_mode,
                drop_style=ds4, drop_content=dc4, layout_scale=lsc4, gamma=g4,
            ).float().chunk(4, 0)
        gl = min(1.0, max(0.0, (prog - 0.35) / 0.35))
        ws_j = ws - 0.6 * gl
        wsp_eff = wsp * (0.4 + 0.6 * gl)
        vr = v_00 + wc * (v_0c - v_00) + ws_j * (v_sc - v_0c) + wsp_eff * (v_s0 - v_00)
        if rescale_phi > 0.0:
            s_ref = v_sc.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            s_raw = vr.flatten(1).std(1).view(B, 1, 1, 1).clamp_min(1e-4)
            vr = rescale_phi * vr * (s_ref / s_raw) + (1.0 - rescale_phi) * vr
        if rnet is not None and alpha_corr > 0.0:
            with bf16_autocast(str(dev)):
                corr = rnet(zz, y16, q32, tid, u_style, t_in, tau_v).float()
            vr = vr + alpha_corr * (1.0 - 0.4 * prog) * corr
        return vr

    grid = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    prev_v = None
    # Note: in Anchor-to-Target EditFlow u runs 0..1 cleanly with dz = du * v (since target_v = z_gt - a);
    # in generative tau-flow (tau0..1), effective step scales by (1 - tau0).
    span = 1.0 if model.edit_flow else (1.0 - tau_v).view(B, 1, 1, 1)
    for i in range(steps):
        p0, p1 = float(grid[i].item()), float(grid[i + 1].item())
        dp = p1 - p0
        dt = dp * span
        v1 = _vel(z, p0)
        if solver == "dpm2m" and prev_v is not None:
            dp_prev = float(grid[i].item() - grid[i - 1].item())
            r = dp / max(dp_prev, 1e-5)
            z = z + dt * (v1 + 0.5 * r * (v1 - prev_v))
        else:
            pm = 0.5 * (p0 + p1)
            v2 = _vel(z + 0.5 * dt * v1, pm)
            z = z + dt * v2
        prev_v = v1
    return z


def _blur_or_drop_y16_v31(y16: torch.Tensor, drop_prob: float = 0.35) -> tuple[torch.Tensor, torch.Tensor]:
    B = y16.shape[0]
    dev = y16.device
    r = torch.rand(B, device=dev)
    dm = r < (0.4 * drop_prob)
    bm = (r >= 0.4 * drop_prob) & (r < drop_prob)
    yb = F.avg_pool2d(y16, 3, stride=1, padding=1)
    yo = torch.where(dm.view(B, 1, 1, 1), torch.zeros_like(y16), torch.where(bm.view(B, 1, 1, 1), yb, y16))
    yo = (yo * (0.85 + 0.30 * torch.rand(B, 1, 1, 1, device=dev)) + 0.025 * torch.randn_like(yo)).clamp(-1.1, 1.1)
    yo = torch.where(dm.view(B, 1, 1, 1), torch.zeros_like(yo), yo)
    return yo, (~dm) & (~bm)


def _build_pc_counts_v31(total_n: int, mode: str = "uniform") -> list[int]:
    if mode != "hard_focus":
        return [total_n // 5 + (1 if s < (total_n % 5) else 0) for s in range(5)]
    weights = [0.22, 0.12, 0.28, 0.14, 0.24]  # ER, Imp, Min, Roc, Ukiyo_e (covers all 5 styles, emphasizes Min/ER/Uki)
    raw = [int(round(total_n * w)) for w in weights]
    raw[2] += total_n - sum(raw)
    return raw


def _hi_step_pixel_and_region_loss(
    critic: _HighTEndpointSWDCritic,
    z1_hat: torch.Tensor,
    z1_tgt: torch.Tensor,
    proj: tuple[torch.Tensor, ...],
    *,
    m_mean: torch.Tensor | None = None,
    m_std: torch.Tensor | None = None,
    reg_weight: float = 0.0,
) -> torch.Tensor:
    """Single-decode endpoint SWD critic + optional spatially-aligned 16x16 style-stat matching."""
    B = len(z1_hat)
    rgb_p = decode_s10(critic.pixel.decoder, z1_hat, dtype=torch.bfloat16, batch=B, enable_grad=True, output_cpu=False).clamp(0.0, 1.0)
    critic.pixel.layers.clear()
    with bf16_autocast(critic.device):
        cur_f = critic.pixel.vgg(rgb_p.float(), multi_scale=False).float()
    cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in critic.pixel.layers)
    critic.pixel.layers.clear()
    with bf16_autocast(critic.device):
        cnx_cur = critic.swd.extract_tokens(rgb_p)
    haar_p = haar_signature(rgb_p)

    with torch.no_grad():
        rgb_t = decode_s10(critic.pixel.decoder, z1_tgt, dtype=torch.bfloat16, batch=B, enable_grad=False, output_cpu=False).clamp(0.0, 1.0)
        critic.pixel.layers.clear()
        with bf16_autocast(critic.device):
            tgt_f = critic.pixel.vgg(rgb_t.float(), multi_scale=False).float()
        tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in critic.pixel.layers)
        critic.pixel.layers.clear()
        with bf16_autocast(critic.device):
            cnx_tgt = critic.swd.extract_tokens(rgb_t)
        haar_t = haar_signature(rgb_t)
        st_t_norm = ((extract_patch16_style_stats(rgb_t) - m_mean) / m_std) if (reg_weight > 0.0 and m_mean is not None) else None

    mom_l = F.smooth_l1_loss((cur_f - tgt_f) / critic.pixel.scale, torch.zeros_like(cur_f), beta=0.20)
    vgg_swd = sum(((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean() for a, b, p in zip(cur_t, tgt_t, proj)) / len(proj)
    cnx_swd = (
        1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), cnx_tgt["rgb"].float(), critic.swd.p_rgb)
        + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), cnx_tgt["s1"].float(), critic.swd.p_s1)
        + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), cnx_tgt["s2"].float(), critic.swd.p_s2)
        + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), cnx_tgt["s3"].float(), critic.swd.p_s3)
    ).mean()
    haar_l = F.l1_loss(haar_p, haar_t)
    loss = 0.25 * mom_l + 0.25 * vgg_swd + 0.32 * cnx_swd + 0.12 * haar_l
    if reg_weight > 0.0 and st_t_norm is not None:
        st_p_norm = (extract_patch16_style_stats(rgb_p) - m_mean) / m_std
        loss = loss + reg_weight * F.smooth_l1_loss(st_p_norm, st_t_norm, beta=0.25)
    return loss


def train_v31_flow_arm(
    arm_name: str,
    *,
    edit_flow: bool,
    use_rcsm: bool,
    bridge_mode: str = "none",
    pc_sampling: str = "uniform",
    pool_c_frac: float = 0.35,
    updates: int = 3500,
    lr: float = 3.0e-4,
    batch_size: int = 128,
    seed_offset: int = 0,
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict:
    """Train V31 flow arm (A0 baseline, A1/A2 EditFlow, or A1b/A2b unified-t NeutralBridge + RCSM)."""
    sanitize_cuda_env()
    seed_all(SEED_V31 + 100 + seed_offset)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats(device)

    run_dir = OUT / "pcore" / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = run_dir / f"{arm_name}_s{updates}.pt"
    rep_p = run_dir / "arm_report.json"
    if rep_p.exists() and smoke_steps == 0:
        print(f"[{arm_name}] Reusing completed arm report.", flush=True)
        return read_json(rep_p)

    raw_bank = build_or_load_raw_k8_bank(device=device)
    rcsm_bank = build_or_load_rcsm_region_bank(raw_bank, device=device)
    pool_c5 = build_or_load_5style_pool_c(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()

    z_all = tr["z"]
    sid_all = tr["sid"].long()
    q32_all = c21["train"]["q32"]
    y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    d16_all = tr["dino_16"]
    c64_all = tr["c_64"]
    norm417_all = raw_bank["norm_417_all"]
    sub_raw417 = raw_bank["sub_raw417"]
    k_proto_bank = rcsm_bank["k_proto"]
    m_proto_bank = rcsm_bank["m_proto"]
    m_mean = rcsm_bank["m_mean"].to(device).float().unsqueeze(0)
    m_std = rcsm_bank["m_std"].to(device).float().unsqueeze(0)
    core_cls = [ci.cpu().long() for ci in raw_bank["core_idx_per_style"]]
    all_cls = [(sid_all == s).nonzero(as_tuple=True)[0] for s in range(5)]

    # Preload 5-style Pool C (5,000 pairs = 1k/style)
    pc_zreal = pool_c5["z_real"]
    pc_zsyn = pool_c5["z_syn"]
    pc_tid = pool_c5["tid"].long()
    pc_ridx = pool_c5["real_idx"].long()
    pc_q32 = pool_c5["q_32"]
    pc_y16 = pool_c5["y_16"]
    pc_d16 = pool_c5["d_16"]
    pc_c64 = pool_c5["c_64"]
    pc_by_tid = [(pc_tid == s).nonzero(as_tuple=True)[0] for s in range(5)]

    # Frozen E-Core for live Anchor generation (z_E) in Anchor-to-Target EditFlow (0.9ms/batch!)
    ecore = None
    if edit_flow:
        ec_sv = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
        ec_stats = ec_sv["raw_stats"].to(device)
        ec_priors = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
        ecore = build_student_model(ec_sv.get("arch", "unet"), ec_stats.shape[-1], device=device).eval().requires_grad_(False)
        ecore.load_state_dict(ec_sv["ema"], strict=True)

    swd_critic = _HighTEndpointSWDCritic(device=device)
    swd_critic.set_moment_scale(torch.cat([z_all[ci[:10]] for ci in core_cls], dim=0))

    model = EditFlowPCoreUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        edit_flow=edit_flow, use_rcsm=use_rcsm, use_gamma=True, normalize_u=True,
    ).to(device)
    n_params = model.n_params()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1.0e-4)
    params_list = list(model.parameters())

    n_pc = int(round(batch_size * pool_c_frac))
    n_self = batch_size - n_pc
    self_counts = _build_style_counts(n_self)
    pc_counts = _build_pc_counts_v31(n_pc, mode=pc_sampling)

    target_steps = smoke_steps if smoke_steps > 0 else updates
    t0 = time.monotonic()

    for step in range(1, target_steps + 1):
        if step <= 200:
            cur_lr = lr * (step / 200.0)
        else:
            frac = (step - 200) / float(max(1, updates - 200))
            cur_lr = 2.0e-5 + 0.5 * (lr - 2.0e-5) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        pools = core_cls if (step % 5 != 0) else all_cls
        idx_self = torch.cat([ci[torch.randint(0, len(ci), (cnt,))] for ci, cnt in zip(pools, self_counts)], dim=0)
        idx_pc = torch.cat([ci[torch.randint(0, len(ci), (cnt,))] for ci, cnt in zip(pc_by_tid, pc_counts)], dim=0)

        z1 = torch.cat([z_all[idx_self], pc_zreal[idx_pc]], dim=0).to(device, non_blocking=True).float()
        x_src = torch.cat([z_all[idx_self], pc_zsyn[idx_pc]], dim=0).to(device, non_blocking=True).float()
        tid = torch.cat([sid_all[idx_self], pc_tid[idx_pc]], dim=0).to(device, non_blocking=True)
        q32 = torch.cat([q32_all[idx_self], pc_q32[idx_pc]], dim=0).to(device, non_blocking=True).float()
        y16 = torch.cat([y16_all[idx_self], pc_y16[idx_pc]], dim=0).to(device, non_blocking=True).float()
        y16_tgt_clean = project_latent_y16_lcn(z1, w_luma, b_luma)
        is_cross_pair = torch.cat([torch.zeros(n_self, dtype=torch.bool), torch.ones(n_pc, dtype=torch.bool)], dim=0).to(device)

        u_ex = torch.cat([norm417_all[idx_self], norm417_all[pc_ridx[idx_pc]]], dim=0).to(device, non_blocking=True).float()
        sub_k = torch.randint(0, 8, (batch_size,))
        u_sub = sub_raw417[tid.cpu(), sub_k].to(device, non_blocking=True).float()
        u_in = torch.where(torch.rand(batch_size, 1, device=device) < 0.75, u_ex, u_sub)

        kp_b = k_proto_bank[tid.cpu(), sub_k].to(device, non_blocking=True).float() if use_rcsm else None
        mp_b = m_proto_bank[tid.cpu(), sub_k].to(device, non_blocking=True).float() if use_rcsm else None

        q32_aug = q32 + 0.06 * torch.randn_like(q32)
        q32_aug = q32_aug - q32_aug.mean(dim=(2, 3), keepdim=True)
        y16_aug, y16_clean_m = _blur_or_drop_y16_v31(y16, drop_prob=0.35)

        ds = torch.rand(batch_size, device=device) < 0.15
        dc = torch.rand(batch_size, device=device) < 0.30
        lscale = torch.where(dc, torch.zeros(batch_size, device=device), 0.25 + 0.75 * torch.rand(batch_size, device=device))
        gamma_b = torch.where(torch.rand(batch_size, device=device) < 0.40,
                              torch.ones(batch_size, device=device),
                              0.15 + 0.85 * torch.rand(batch_size, device=device))

        eps = torch.randn_like(z1)
        vel_scale = torch.ones((batch_size, 1, 1, 1), device=device)
        if edit_flow:
            c64 = torch.cat([c64_all[idx_self], pc_c64[idx_pc]], dim=0).to(device, non_blocking=True).float()
            lam_b = 0.55 + 0.45 * torch.rand(batch_size, device=device)
            with torch.no_grad():
                z_e = ecore(x_src, c64, q32, tid, lam_b, ec_stats, ec_priors, noise=eps).float()
            r_tau = torch.rand(batch_size, device=device)
            tau0_b = torch.where(
                r_tau < 0.22, torch.zeros(batch_size, device=device),
                torch.where(r_tau < 0.50, 0.20 + 0.40 * torch.rand(batch_size, device=device),
                            0.60 + 0.25 * torch.rand(batch_size, device=device)),
            )
            anchor = (1.0 - tau0_b).view(batch_size, 1, 1, 1) * eps + tau0_b.view(batch_size, 1, 1, 1) * z_e
            time_u = torch.rand(batch_size, device=device)
            zt = (1.0 - time_u).view(batch_size, 1, 1, 1) * anchor + time_u.view(batch_size, 1, 1, 1) * z1
            target_v = z1 - anchor
        elif bridge_mode == "neutral_bridge" and n_pc > 0:
            tau0_b = None
            t_self = torch.rand(n_self, device=device)
            zt_self = (1.0 - t_self).view(-1, 1, 1, 1) * eps[:n_self] + t_self.view(-1, 1, 1, 1) * z1[:n_self]
            tv_self = z1[:n_self] - eps[:n_self]

            tau0_pc = 0.25 + 0.47 * torch.rand(n_pc, device=device)
            a_pc = torch.rand(n_pc, device=device)
            t_pc = tau0_pc + a_pc * (1.0 - tau0_pc)
            z_tau_pc = (1.0 - tau0_pc).view(-1, 1, 1, 1) * eps[n_self:] + tau0_pc.view(-1, 1, 1, 1) * x_src[n_self:]
            zt_pc = (1.0 - a_pc).view(-1, 1, 1, 1) * z_tau_pc + a_pc.view(-1, 1, 1, 1) * z1[n_self:]
            tv_pc = (z1[n_self:] - z_tau_pc) / (1.0 - tau0_pc).view(-1, 1, 1, 1)

            time_u = torch.cat([t_self, t_pc], dim=0)
            zt = torch.cat([zt_self, zt_pc], dim=0)
            target_v = torch.cat([tv_self, tv_pc], dim=0)
            vel_scale = torch.cat([
                torch.ones((n_self, 1, 1, 1), device=device),
                (1.0 - tau0_pc).view(n_pc, 1, 1, 1),
            ], dim=0)
        else:
            tau0_b = None
            time_u = torch.rand(batch_size, device=device)
            zt = (1.0 - time_u).view(batch_size, 1, 1, 1) * eps + time_u.view(batch_size, 1, 1, 1) * z1
            target_v = z1 - eps

        opt.zero_grad(set_to_none=True)
        with bf16_autocast(device):
            pred_v = model(zt, y16_aug, q32_aug, tid, u_in, time_u,
                           tau0=tau0_b, k_proto=kp_b, m_proto=mp_b, rcsm_mode="matched",
                           drop_style=ds, drop_content=dc, layout_scale=lscale, gamma=gamma_b)
            phuber = _pseudo_huber_velocity(pred_v * vel_scale, target_v * vel_scale, delta=0.05)
            z1_hat = (zt + (1.0 - time_u).view(batch_size, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
            y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
            w_st = (time_u > 0.25).float() * (~dc).float() * y16_clean_m.float() * (gamma_b > 0.75).float()
            # Keep st_loss strictly coarse on cross-style pairs so flat targets (Minimalism/Ukiyo_e) aren't locked to source interior
            st_full = (y16_hat - y16_tgt_clean).abs().mean(dim=(1, 2, 3))
            st_coarse = (F.avg_pool2d(y16_hat, 4, 4) - F.avg_pool2d(y16_tgt_clean, 4, 4)).abs().mean(dim=(1, 2, 3))
            st_ps = torch.where(is_cross_pair, st_coarse, st_full)
            st_loss = (st_ps * w_st).sum() / w_st.sum().clamp_min(1.0)
            loss_main = phuber + 0.10 * st_loss

        loss_main.backward()

        pix_val = 0.0
        if step % 2 == 0:
            hi_idx = ((time_u >= 0.55) & (time_u <= 0.95) & (~dc)).nonzero().flatten()
            if len(hi_idx) >= 2:
                pick = hi_idx[:6]
                g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
                opt.zero_grad(set_to_none=True)

                pg_s = torch.Generator(device=device).manual_seed(SEED_V31 + 7000 + step)
                proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q for c in (64, 128, 256))
                with bf16_autocast(device):
                    pv_hi = model(
                        zt[pick], y16_aug[pick], q32_aug[pick], tid[pick], u_in[pick], time_u[pick],
                        tau0=(tau0_b[pick] if tau0_b is not None else None),
                        k_proto=(kp_b[pick] if kp_b is not None else None),
                        m_proto=(mp_b[pick] if mp_b is not None else None),
                        rcsm_mode="matched", drop_style=ds[pick], drop_content=dc[pick],
                        layout_scale=lscale[pick], gamma=gamma_b[pick],
                    )
                    z1_hi = (zt[pick] + (1.0 - time_u[pick]).view(-1, 1, 1, 1) * pv_hi.float()).clamp(-5.5, 5.5)
                l_pix = _hi_step_pixel_and_region_loss(
                    swd_critic, z1_hi, z1[pick], proj,
                    m_mean=m_mean, m_std=m_std, reg_weight=(0.25 if use_rcsm else 0.0),
                )
                pix_val = float(l_pix.item())
                l_pix.backward()

                norm_pix = math.sqrt(sum(float(p.grad.square().sum().item()) for p in params_list if p.grad is not None))
                scale = min(2.0, (0.25 * norm_main) / max(norm_pix, 1e-6))
                for p, gm in zip(params_list, g_main):
                    if p.grad is not None and gm is not None:
                        p.grad.mul_(scale).add_(gm)
                    elif gm is not None:
                        p.grad = gm

        gn = torch.nn.utils.clip_grad_norm_(params_list, 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in params_list], 0.004)

        if step == 1 or step % 400 == 0 or step == target_steps:
            dt = (time.monotonic() - t0) / step
            print(
                f"[{arm_name}] {step:4d}/{target_steps} phuber={float(phuber):.4f} st={float(st_loss):.4f} "
                f"pix={pix_val:.4f} gn={float(gn):.2f} ({dt:.3f}s/st)",
                flush=True,
            )

    vram_gb = assert_vram_budget(device=device, tag=arm_name)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    if smoke_steps > 0:
        del model, opt, swd_critic, ema, ecore
        gc.collect()
        torch.cuda.empty_cache()
        return {"arm": arm_name, "params": n_params, "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min}

    atomic_save(
        {"ema": ema.state_dict(), "step": updates, "params": n_params,
         "edit_flow": edit_flow, "use_rcsm": use_rcsm, "use_gamma": True, "normalize_u": True},
        ckpt_p,
    )
    del model, opt, swd_critic, ema, ecore
    gc.collect()
    torch.cuda.empty_cache()

    evals = eval_v31_arm(arm_name, ckpt_p, device=device)
    controls = {}
    if use_rcsm:
        for mode in ("random", "global_avg"):
            controls[mode] = eval_v31_arm(f"{arm_name}_ctrl_{mode}", ckpt_p, levels=(0.85, 1.00, 1.25), rcsm_mode=mode, device=device)

    rep = {
        "updated_utc": utc(),
        "arm": arm_name,
        "params": n_params,
        "edit_flow": edit_flow,
        "use_rcsm": use_rcsm,
        "pool_c_frac": pool_c_frac,
        "updates": updates,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "ckpt": str(ckpt_p),
        "levels": evals,
        "rcsm_controls": controls,
    }
    save_json(rep_p, rep)
    print(f"[{arm_name} DONE] train={elapsed_min}m vram={vram_gb:.2f}GB -> {rep_p}", flush=True)
    return rep


def _regional_energy_and_grad(
    critic: _HighTEndpointSWDCritic,
    z_u: torch.Tensor,
    v_p: torch.Tensor,
    t_eff: torch.Tensor,
    zr: torch.Tensor,
    p_reg: torch.Tensor,
    m_mean: torch.Tensor,
    m_std: torch.Tensor,
    step: int,
    device: str,
    micro_bs: int = 6,
) -> tuple[float, torch.Tensor]:
    """Compute standardized regional energy and d(energy)/d(z_u) via micro-batched single S10 decode."""
    B = len(z_u)
    pg_s = torch.Generator(device=device).manual_seed(SEED_V31 + 9000 + step)
    proj = tuple(torch.linalg.qr(torch.randn(c, 32, device=device, generator=pg_s), mode="reduced").Q for c in (64, 128, 256))
    grads = []
    energy_total = 0.0
    for st in range(0, B, micro_bs):
        sl = slice(st, min(st + micro_bs, B))
        mb = sl.stop - sl.start
        z_sub = z_u[sl].detach().requires_grad_(True)
        z1_sub = (z_sub + (1.0 - t_eff[sl]).view(-1, 1, 1, 1) * v_p[sl].detach()).clamp(-5.5, 5.5)
        rgb_p = decode_s10(critic.pixel.decoder, z1_sub, dtype=torch.bfloat16, batch=mb, enable_grad=True, output_cpu=False).clamp(0.0, 1.0)
        critic.pixel.layers.clear()
        with bf16_autocast(device):
            cur_f = critic.pixel.vgg(rgb_p.float(), multi_scale=False).float()
        cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in critic.pixel.layers)
        critic.pixel.layers.clear()
        with bf16_autocast(device):
            cnx_cur = critic.swd.extract_tokens(rgb_p)
        haar_p = haar_signature(rgb_p)
        st16_p = (extract_patch16_style_stats(rgb_p) - m_mean) / m_std

        with torch.no_grad():
            rgb_t = decode_s10(critic.pixel.decoder, zr[sl], dtype=torch.bfloat16, batch=mb, enable_grad=False, output_cpu=False).clamp(0.0, 1.0)
            critic.pixel.layers.clear()
            with bf16_autocast(device):
                tgt_f = critic.pixel.vgg(rgb_t.float(), multi_scale=False).float()
            tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float().flatten(2).transpose(1, 2) for x in critic.pixel.layers)
            critic.pixel.layers.clear()
            with bf16_autocast(device):
                cnx_tgt = critic.swd.extract_tokens(rgb_t)
            haar_t = haar_signature(rgb_t)
            st16_t = (extract_patch16_style_stats(rgb_t) - m_mean) / m_std

        mom_l = F.smooth_l1_loss((cur_f - tgt_f) / critic.pixel.scale, torch.zeros_like(cur_f), beta=0.20)
        vgg_swd = sum(((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean() for a, b, p in zip(cur_t, tgt_t, proj)) / len(proj)
        cnx_swd = (
            1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), cnx_tgt["rgb"].float(), critic.swd.p_rgb)
            + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), cnx_tgt["s1"].float(), critic.swd.p_s1)
            + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), cnx_tgt["s2"].float(), critic.swd.p_s2)
            + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), cnx_tgt["s3"].float(), critic.swd.p_s3)
        ).mean()
        haar_l = F.l1_loss(haar_p, haar_t)
        l_swd = 0.25 * mom_l + 0.25 * vgg_swd + 0.32 * cnx_swd + 0.12 * haar_l
        l_reg_swd = sliced_wasserstein_1d(st16_p.flatten(2).transpose(1, 2), st16_t.flatten(2).transpose(1, 2), p_reg).mean()
        l_reg_map = F.smooth_l1_loss(st16_p, st16_t, beta=0.25)
        e_sub = l_swd + 0.20 * l_reg_swd + 0.15 * l_reg_map
        grads.append(torch.autograd.grad(e_sub, z_sub)[0].detach())
        energy_total += float(e_sub.detach()) * (mb / B)
    return energy_total, torch.cat(grads, 0)


def train_and_eval_a3_correction(
    base_arm_ckpt: Path,
    *,
    arm_name: str = "A3_RegionalCorr",
    updates: int = 2500,
    lr: float = 3.0e-4,
    batch_size: int = 24,
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict:
    """Train RegionalCorrectionNet (R_phi) by amortized gradient distillation g_t = -dL_regional/dz_t."""
    sanitize_cuda_env()
    seed_all(SEED_V31 + 300)
    torch.cuda.reset_peak_memory_stats(device)

    run_dir = OUT / "pcore" / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = run_dir / f"{arm_name}_s{updates}.pt"
    rep_p = run_dir / "arm_report.json"
    if rep_p.exists() and smoke_steps == 0:
        return read_json(rep_p)

    base_sv = torch.load(base_arm_ckpt, map_location="cpu", weights_only=False)
    edit_flow = bool(base_sv.get("edit_flow", True))
    use_rcsm = bool(base_sv.get("use_rcsm", False))
    base_m = EditFlowPCoreUNet(
        base_dim=144, u_dim=417, cond_dim=320, edit_flow=edit_flow, use_rcsm=use_rcsm, use_gamma=True, normalize_u=True,
    ).to(device).eval().requires_grad_(False)
    base_m.load_state_dict(base_sv["ema"], strict=True)

    raw_bank = build_or_load_raw_k8_bank(device=device)
    rcsm_bank = build_or_load_rcsm_region_bank(raw_bank, device=device)
    pool_c5 = build_or_load_5style_pool_c(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]

    ec_sv = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    ec_stats = ec_sv["raw_stats"].to(device)
    ec_priors = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), ec_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)

    # Independent zero-referee regional perceptual critic (S10-BF16 + Oklab region SWD + ConvNeXt/VGG Patch-SWD)
    critic = _HighTEndpointSWDCritic(device=device)
    core_cls = [ci.cpu().long() for ci in raw_bank["core_idx_per_style"]]
    critic.set_moment_scale(torch.cat([tr["z"][ci[:10]] for ci in core_cls], dim=0))
    p_reg = torch.linalg.qr(torch.randn(16, 32, device=device, generator=torch.Generator(device=device).manual_seed(SEED_V31 + 310)), mode="reduced").Q

    rnet = RegionalCorrectionNet(base_dim=80, u_dim=417, cond_dim=192).to(device)
    ema_r = copy.deepcopy(rnet).eval().requires_grad_(False)
    opt = torch.optim.AdamW(rnet.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-4)

    pc_zsyn, pc_zreal, pc_tid, pc_ridx = pool_c5["z_syn"], pool_c5["z_real"], pool_c5["tid"].long(), pool_c5["real_idx"].long()
    pc_q32, pc_c64, pc_y16 = pool_c5["q_32"], pool_c5["c_64"], pool_c5["y_16"]
    sub_raw417 = raw_bank["sub_raw417"]
    norm417_all = raw_bank["norm_417_all"]
    k_proto_bank, m_proto_bank = rcsm_bank["k_proto"], rcsm_bank["m_proto"]
    m_mean = rcsm_bank["m_mean"].to(device).float().unsqueeze(0)
    m_std = rcsm_bank["m_std"].to(device).float().unsqueeze(0)

    target_steps = smoke_steps if smoke_steps > 0 else updates
    t0 = time.monotonic()

    for step in range(1, target_steps + 1):
        pick = torch.randint(0, len(pc_tid), (batch_size,))
        xs = pc_zsyn[pick].to(device).float()
        zr = pc_zreal[pick].to(device).float()
        ti = pc_tid[pick].to(device)
        q32 = pc_q32[pick].to(device).float()
        c64 = pc_c64[pick].to(device).float()
        y16 = pc_y16[pick].to(device).float()
        sk = torch.randint(0, 8, (batch_size,))
        u_in = torch.where(torch.rand(batch_size, 1, device=device) < 0.75,
                           norm417_all[pc_ridx[pick]].to(device).float(),
                           sub_raw417[ti.cpu(), sk].to(device).float())
        kp = k_proto_bank[ti.cpu(), sk].to(device).float() if use_rcsm else None
        mp = m_proto_bank[ti.cpu(), sk].to(device).float() if use_rcsm else None

        eps = torch.randn_like(xs)
        lam_b = 0.60 + 0.40 * torch.rand(batch_size, device=device)
        with torch.no_grad():
            ze = ecore(xs, c64, q32, ti, lam_b, ec_stats, ec_priors, noise=eps).float()
            tau0 = 0.25 + 0.60 * torch.rand(batch_size, device=device)
            anc = (1.0 - tau0).view(-1, 1, 1, 1) * eps + tau0.view(-1, 1, 1, 1) * ze
            u_t = 0.10 + 0.75 * torch.rand(batch_size, device=device)
            z_u = (1.0 - u_t).view(-1, 1, 1, 1) * anc + u_t.view(-1, 1, 1, 1) * zr
            t_in = u_t if edit_flow else (tau0 + u_t * (1.0 - tau0))
            v_p = base_m(z_u, y16, q32, ti, u_in, t_in, tau0=tau0, k_proto=kp, m_proto=mp, rcsm_mode="matched").float()

        # Exact amortized regional energy gradient target g_t = -d L_reg(z_u + (1-t_eff)*v_p) / d z_u
        energy, grad_z = _regional_energy_and_grad(critic, z_u, v_p, t_in, zr, p_reg, m_mean, m_std, step, device, micro_bs=6)
        g_target = (-grad_z).clamp(-2.5, 2.5)
        # Normalize per sample to stable magnitude matching P-Core velocity scale
        g_rms = g_target.square().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6).sqrt()
        g_target = (g_target / g_rms).clamp(-3.5, 3.5)

        opt.zero_grad(set_to_none=True)
        with bf16_autocast(device):
            r_pred = rnet(z_u, y16, q32, ti, u_in, t_in, tau0).float()
            loss_r = F.smooth_l1_loss(r_pred, g_target, beta=0.25)
        loss_r.backward()
        gn = torch.nn.utils.clip_grad_norm_(rnet.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema_r.parameters()), [p.detach() for p in rnet.parameters()], 0.005)

        if step == 1 or step % 400 == 0 or step == target_steps:
            dt = (time.monotonic() - t0) / step
            print(f"[{arm_name}] {step:4d}/{target_steps} loss_r={float(loss_r):.4f} E={float(energy):.4f} gn={float(gn):.2f} ({dt:.3f}s/st)", flush=True)

    vram_gb = assert_vram_budget(device=device, tag=arm_name)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    if smoke_steps > 0:
        del base_m, ecore, critic, rnet, ema_r, opt
        gc.collect()
        torch.cuda.empty_cache()
        return {"arm": arm_name, "params": int(sum(p.numel() for p in RegionalCorrectionNet().parameters())), "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min}

    atomic_save({"ema": ema_r.state_dict(), "base_ckpt": str(base_arm_ckpt), "step": updates}, ckpt_p)
    del base_m, ecore, critic, rnet, ema_r, opt
    gc.collect()
    torch.cuda.empty_cache()

    evals = {}
    for a_val in (0.25, 0.50):
        evals[f"alpha_{int(a_val*100)}"] = eval_v31_arm(
            f"{arm_name}_a{int(a_val*100)}", base_arm_ckpt,
            levels=(0.75, 0.85, 1.00, 1.25), rnet_ckpt=ckpt_p, alpha_corr=a_val, device=device,
        )
    rep = {"updated_utc": utc(), "arm": arm_name, "train_min": elapsed_min, "peak_vram_gb": round(vram_gb, 3), "ckpt": str(ckpt_p), "evals": evals}
    save_json(rep_p, rep)
    print(f"[{arm_name} DONE] train={elapsed_min}m -> {rep_p}", flush=True)
    return rep


@torch.no_grad()
def eval_v31_arm(
    arm_name: str,
    pcore_ckpt: Path,
    *,
    levels: tuple[float, ...] = (0.75, 0.85, 1.00, 1.25, 1.50),
    rcsm_mode: str = "matched",
    rnet_ckpt: Path | None = None,
    alpha_corr: float = 0.0,
    device: str = "cuda",
) -> dict:
    """Full 750 canonical measurement on any V31 P-Core arm."""
    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pc_sv = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    edit_flow = bool(pc_sv.get("edit_flow", False))
    use_rcsm = bool(pc_sv.get("use_rcsm", False))
    pcore = EditFlowPCoreUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        edit_flow=edit_flow, use_rcsm=use_rcsm, use_gamma=True, normalize_u=True,
    ).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_sv["ema"], strict=True)

    rnet = None
    if rnet_ckpt is not None:
        rs = torch.load(rnet_ckpt, map_location="cpu", weights_only=False)
        rnet = RegionalCorrectionNet(base_dim=80, u_dim=417, cond_dim=192).to(device).eval().requires_grad_(False)
        rnet.load_state_dict(rs["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)
    rcsm_bank = build_or_load_rcsm_region_bank(raw_bank, device=device) if use_rcsm else None
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    c64_750 = ts["c_64"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    sub_scene = raw_bank["sub_scene"].to(device).float() if use_rcsm else None
    kp_bank = rcsm_bank["k_proto"].to(device).float() if use_rcsm else None
    mp_bank = rcsm_bank["m_proto"].to(device).float() if use_rcsm else None

    draft_cache: dict[float, torch.Tensor] = {}
    out = {}
    for s_val in levels:
        lvl_tag = f"s{int(round(s_val*100)):03d}"
        full_tag = f"{arm_name}_{lvl_tag}"
        m_dir = OUT / "measured" / full_tag
        if not (m_dir / "summary_v31.json").exists():
            kw = default_knob_schedule(s_val, use_gamma=True)
            lam = round(float(kw["draft_lambda"]), 3)
            if kw["tau0"] > 0.0 and lam not in draft_cache:
                chunks = []
                for st in range(0, len(tasks), 32):
                    sl = slice(st, min(st + 32, len(tasks)))
                    chunks.append(ecore(
                        z_src[sl].to(device).float(), c64_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                        tid_750[sl].to(device), torch.full((sl.stop - sl.start,), lam, device=device),
                        raw_stats, priors, noise=eps_750[sl].to(device).float(),
                    ).cpu().half())
                draft_cache[lam] = torch.cat(chunks, 0)
            ze_pool = draft_cache[lam] if kw["tau0"] > 0.0 else None

            writer = RawWriterV29(full_tag, dec=dec, device=device)
            writer.path = OUT / "raw" / full_tag
            writer.path.mkdir(parents=True, exist_ok=True)
            kw_call = {k: v for k, v in kw.items() if k != "draft_lambda"}
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                ti = tid_750[sl].to(device)
                db = d16_750[sl].to(device).float()
                u_st = match_raw_k8_submode(db, ti, raw_bank)
                kp, mp = None, None
                if use_rcsm:
                    sc = F.normalize(F.avg_pool2d(db, 4).flatten(1), dim=-1)
                    sk = torch.einsum("bd,bkd->bk", sc, sub_scene[ti]).argmax(dim=1)
                    kp, mp = kp_bank[ti, sk], mp_bank[ti, sk]
                ze = ze_pool[sl].to(device).float() if ze_pool is not None else None
                zo = integrate_v31_trajectory(
                    pcore, ze, eps_750[sl].to(device).float(),
                    y16_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                    ti, u_st, steps=6, solver="dpm2m",
                    k_proto=kp, m_proto=mp, rcsm_mode=rcsm_mode,
                    rnet=rnet, alpha_corr=alpha_corr, **kw_call,
                )
                writer.write_batch(zo, tasks[sl])
            writer.finalize(arm=full_tag, s=s_val, schedule=kw, rcsm_mode=rcsm_mode, alpha_corr=alpha_corr)
            summary = run_measure_subprocess(OUT / "raw" / full_tag, m_dir, arm_name=full_tag, device=device)
            save_json(m_dir / "summary_v31.json", summary)

        summary = read_json(m_dir / "summary_v31.json")
        c = summary["cross600"]
        pt_s = {k[:3]: round(v["dino_s"], 3) for k, v in summary.get("per_target_cross120", {}).items()}
        pt_t1 = {k[:3]: round(v["csd_top1"] * 100, 1) for k, v in summary.get("per_target_cross120", {}).items()}
        out[lvl_tag] = {
            "csd_top1": round(c["csd_top1"], 4),
            "dino_s": round(c["dino_s"], 4),
            "dino_c": round(c["dino_c"], 4),
            "clip_s": round(c["clip_s"], 4),
            "lpips": round(c["lpips"], 4),
            "same150_top1": round(summary["same150"]["csd_top1"], 4),
            "same150_dino_c": round(summary["same150"]["dino_c"], 4),
            "per_tgt_dino_s": pt_s,
            "per_tgt_top1": pt_t1,
        }
        print(
            f"[V31 EVAL] {full_tag:28s} | C={c['dino_c']:.4f} S={c['dino_s']:.4f} "
            f"Top1={c['csd_top1']*100:5.2f}% LP={c['lpips']:.4f} Same={summary['same150']['csd_top1']*100:5.1f}% "
            f"| S_tgt:{pt_s}",
            flush=True,
        )

    del ecore, pcore, rnet, dec
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_v31_suite(arms: str = "A0,A1,A2,A3", updates: int = 3500, smoke: bool = False, device: str = "cuda") -> dict:
    selected = [a.strip() for a in arms.split(",") if a.strip()]
    out = {}
    if "A0" in selected:
        out["A0"] = train_v31_flow_arm(
            "A0_5StylePoolC", edit_flow=False, use_rcsm=False, pool_c_frac=0.35,
            updates=updates, seed_offset=1, smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A1" in selected:
        out["A1"] = train_v31_flow_arm(
            "A1_EditFlow", edit_flow=True, use_rcsm=False, pool_c_frac=0.55,
            updates=updates, seed_offset=2, smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A2" in selected:
        out["A2"] = train_v31_flow_arm(
            "A2_EditFlow_RCSM", edit_flow=True, use_rcsm=True, pool_c_frac=0.55,
            updates=updates, seed_offset=3, smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A1b" in selected:
        out["A1b"] = train_v31_flow_arm(
            "A1b_NeutralBridge", edit_flow=False, use_rcsm=False,
            bridge_mode="neutral_bridge", pc_sampling="hard_focus", pool_c_frac=0.40,
            updates=updates, seed_offset=4, smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A2b" in selected:
        out["A2b"] = train_v31_flow_arm(
            "A2b_NeutralBridge_RCSM", edit_flow=False, use_rcsm=True,
            bridge_mode="neutral_bridge", pc_sampling="hard_focus", pool_c_frac=0.40,
            updates=updates, seed_offset=5, smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A3_PStar" in selected:
        pstar_ckpt = Path("runs/v29_biglittle/pcore/PStar_seed0/PStar_seed0_s3500.pt")
        out["A3_PStar"] = train_and_eval_a3_correction(
            pstar_ckpt, arm_name="A3_PStar_RegionalCorr",
            updates=min(2500, updates), smoke_steps=(6 if smoke else 0), device=device,
        )
    if "A3" in selected:
        # Select best base EditFlow arm (A2 if strictly stronger S@s085, else A1)
        base_ckpt = OUT / "pcore/A1_EditFlow/A1_EditFlow_s{}.pt".format(updates)
        if not smoke and "A2" in out and out["A2"]["levels"]["s085"]["dino_s"] >= out.get("A1", {}).get("levels", {}).get("s085", {}).get("dino_s", -1):
            base_ckpt = Path(out["A2"]["ckpt"])
        elif not smoke and "A1" in out:
            base_ckpt = Path(out["A1"]["ckpt"])
        elif smoke:
            # Smoke directly on EditFlow checkpoint-free base? Save temp smoke base if needed
            base_ckpt = OUT / "pcore/_smoke_base.pt"
            tmp_m = EditFlowPCoreUNet(base_dim=144, u_dim=417, cond_dim=320, edit_flow=True, use_rcsm=True)
            atomic_save({"ema": tmp_m.state_dict(), "edit_flow": True, "use_rcsm": True}, base_ckpt)
        out["A3"] = train_and_eval_a3_correction(base_ckpt, updates=min(2500, updates), smoke_steps=(6 if smoke else 0), device=device)

    if not smoke:
        # Paired bootstrap vs A0 & cross comparison + RCSM causal difference
        ci = {}
        if (OUT / "measured/A0_5StylePoolC_s085/eval.json").exists():
            r_a0 = read_json(OUT / "measured/A0_5StylePoolC_s085/eval.json")["rows"]
            for tag, dir_n in (
                ("A1_minus_A0", "A1_EditFlow_s085"),
                ("A2_minus_A0", "A2_EditFlow_RCSM_s085"),
                ("A1b_minus_A0", "A1b_NeutralBridge_s085"),
                ("A2b_minus_A0", "A2b_NeutralBridge_RCSM_s085"),
            ):
                if (OUT / "measured" / dir_n / "eval.json").exists():
                    ci[tag] = paired_cluster_ci(read_json(OUT / "measured" / dir_n / "eval.json")["rows"], r_a0)
        if (OUT / "measured/A2b_NeutralBridge_RCSM_s085/eval.json").exists():
            r_m = read_json(OUT / "measured/A2b_NeutralBridge_RCSM_s085/eval.json")["rows"]
            for ctrl in ("random", "global_avg"):
                p_c = OUT / f"measured/A2b_NeutralBridge_RCSM_ctrl_{ctrl}_s085/eval.json"
                if p_c.exists():
                    ci[f"A2b_matched_minus_{ctrl}"] = paired_cluster_ci(r_m, read_json(p_c)["rows"])
        summary = {"updated_utc": utc(), "arms": out, "paired_ci_s085": ci}
        save_json(OUT / "v31_ablation_summary.json", summary)
        print(f"[V31 SUITE DONE] -> {OUT / 'v31_ablation_summary.json'}", flush=True)
        return summary
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V31 A0-A3 Paradigm Upgrade Experiments")
    ap.add_argument("--arms", default="A0,A1,A2,A3")
    ap.add_argument("--updates", type=int, default=3500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_v31_suite(arms=args.arms, updates=args.updates, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
