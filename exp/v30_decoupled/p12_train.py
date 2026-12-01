"""V30 Phase P1+P2: Boundary/Interior Decoupled P-Core 4-Arm Ablation (B0, B1, B2, B3).

Anchored directly by V30 P0 diagnostics:
  - Velocity loss uses calibrated Pseudo-Huber delta=0.50 (fixing P0.3 13-20x attenuation at delta=0.05).
  - Keeps Q32 16x16 active (verified causal +0.063..+0.192 DINO-C across tau=0.75..0.0 in P0.2).
  - B0: Base + delta=0.50 + uniform st_loss + standard high-t SWD critic.
  - B1 (P1 only): Target-driven M_edge / M_int decoupling via d_b interior release + interior clutter aug.
  - B2 (P2 only): Dual-region boundary/interior distribution supervision (Oklab + TV-flatness + Coherence/Grad SWD).
  - B3 (P1 + P2): Combined boundary/interior content-style decoupling.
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
from exp.v28_unified.student_models import PixelBridgeV28, build_student_model
from exp.v29_biglittle import (
    ECORE_CKPT,
    POOL_C_PATH,
    SEED_V29,
    STYLES,
    RawWriterV29,
    assert_vram_budget,
    atomic_save,
    run_measure_v29,
)
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase1_train import _build_style_counts
from exp.v29_biglittle.phase2_tune import default_knob_schedule, integrate_pcore_trajectory
from exp.v27_single.train_prism1plus import haar_signature
from exp.v30_decoupled import OUT, SEED_V30
from exp.v30_decoupled.p0_diagnose import structure_tensor_edge_mask
from src.eval.metrics import paired_cluster_ci
from src.eval.runner import run_measure_subprocess
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import REPO as ROOT, bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import dwt2_haar, rgb_to_oklab


def _pseudo_huber_velocity(pred_v: torch.Tensor, target_v: torch.Tensor, delta: float = 0.50) -> torch.Tensor:
    diff = pred_v.float() - target_v.float()
    return (torch.sqrt(diff.square().mean(dim=(1, 2, 3)) + delta * delta) - delta).mean()


def _interior_haar_energy(oklab_l: torch.Tensor, m_int: torch.Tensor) -> torch.Tensor:
    """Zero-parameter M_int-weighted 2-level Haar interior energy per sample (B, 4)."""
    ll1, lh1, hl1, hh1 = dwt2_haar(oklab_l.float())
    _, lh2, hl2, hh2 = dwt2_haar(ll1)
    mi1 = F.avg_pool2d(m_int.float(), 2)
    mi2 = F.avg_pool2d(m_int.float(), 4)
    w1 = mi1.sum(dim=(1, 2, 3)).clamp_min(1e-4)
    w2 = mi2.sum(dim=(1, 2, 3)).clamp_min(1e-4)
    e_lh1 = (lh1.square() * mi1).sum(dim=(1, 2, 3)) / w1
    e_hl1 = (hl1.square() * mi1).sum(dim=(1, 2, 3)) / w1
    e_hh1 = (hh1.square() * mi1).sum(dim=(1, 2, 3)) / w1
    e_hf2 = ((lh2.square() + hl2.square() + hh2.square()) / 3.0 * mi2).sum(dim=(1, 2, 3)) / w2
    return torch.stack([e_lh1, e_hl1, e_hh1, e_hf2], dim=1)


def compute_interior_relaxation_db(
    e_src: torch.Tensor,
    e_tgt: torch.Tensor,
    *,
    eps: float = 1e-6,
    max_db: float = 3.0,
) -> torch.Tensor:
    """Compute target-driven interior relaxation strength d_b >= 0 without style special cases."""
    ratio = torch.log((e_src.float() + eps) / (e_tgt.float() + eps)).clamp_min(0.0)
    return ratio.mean(dim=-1).clamp(0.0, max_db)


def build_or_load_v30_edge_cache(raw_bank: dict, device: str = "cuda") -> dict:
    """Precompute M_edge_16 masks and K=8 interior variation energy E_inside on 8,100 training images."""
    cache_p = OUT / "cache/v30_edge_interior_cache.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    tr = v18["train"]
    z_all = tr["z"]
    sid_all = tr["sid"].long()
    d16_all = tr["dino_16"].float()
    sub_scene = raw_bank["sub_scene"].to(device).float()

    dec = load_s10_decoder(device)
    N = len(z_all)
    me16_list, e_int_list, sub_idx_list = [], [], []
    with torch.no_grad():
        for st in range(0, N, 64):
            sl = slice(st, min(st + 64, N))
            rgb = decode_s10(dec, z_all[sl].to(device).float(), batch=64, output_cpu=False).clamp(0.0, 1.0)
            me512, mi512 = structure_tensor_edge_mask(rgb)
            me16 = F.avg_pool2d(me512, kernel_size=32, stride=32).clamp(0.0, 1.0)
            ok_l = rgb_to_oklab(rgb)[:, 0:1]
            e_int = _interior_haar_energy(ok_l, mi512)

            sc = F.normalize(F.avg_pool2d(d16_all[sl].to(device), 4).flatten(1), dim=-1)
            sub_k = torch.einsum("bd,bkd->bk", sc, sub_scene[sid_all[sl].to(device)]).argmax(dim=1)
            me16_list.append(me16.cpu().half())
            e_int_list.append(e_int.cpu())
            sub_idx_list.append(sub_k.cpu())

    del dec
    gc.collect()
    torch.cuda.empty_cache()

    me16_all = torch.cat(me16_list, dim=0)
    e_int_all = torch.cat(e_int_list, dim=0)
    sub_k_all = torch.cat(sub_idx_list, dim=0)
    e_sub = torch.zeros(5, 8, 4, dtype=torch.float32)
    for s in range(5):
        for k in range(8):
            m = (sid_all == s) & (sub_k_all == k)
            if m.any():
                e_sub[s, k] = e_int_all[m].mean(dim=0)

    # Also precompute Pool C source E_inside & source M_edge_16 if available
    pc_payload = {}
    if POOL_C_PATH.exists():
        pc = torch.load(POOL_C_PATH, map_location="cpu", weights_only=False)
        pc_ridx = pc["real_idx"].long()
        pc_payload = {
            "e_int_src": e_int_all[pc_ridx],
            "me16_src": me16_all[pc_ridx],
        }

    payload = {
        "m_edge_16": me16_all,
        "e_inside_all": e_int_all,
        "e_inside_sub": e_sub,
        "sub_k_all": sub_k_all,
        "pool_c_aux": pc_payload,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    atomic_save(payload, cache_p)
    print(f"[V30 Cache] built N={N} in {payload['wall_sec']:.1f}s -> {cache_p}", flush=True)
    return payload


def augment_y16_with_p1_clutter(
    y16: torch.Tensor,
    m_edge_16: torch.Tensor,
    d_b: torch.Tensor,
    *,
    drop_prob: float = 0.35,
    kappa_in: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Augment y16_lcn keeping M_edge contours crisp while injecting M_int clutter proportional to d_b > 0."""
    B = y16.shape[0]
    dev = y16.device
    r = torch.rand(B, device=dev)
    drop_m = r < (0.4 * drop_prob)
    blur_m = (r >= 0.4 * drop_prob) & (r < drop_prob)
    y_blur = F.avg_pool2d(y16, kernel_size=3, stride=1, padding=1)
    y_out = torch.where(drop_m.view(B, 1, 1, 1), torch.zeros_like(y16), y16)
    y_out = torch.where(blur_m.view(B, 1, 1, 1), y_blur, y_out)

    scale = 0.88 + 0.24 * torch.rand(B, 1, 1, 1, device=dev)
    y_out = y_out * scale + 0.025 * torch.randn_like(y_out)

    # Smooth interior texture noise proportional to (1 - exp(-kappa_in * d_b)), zero on M_edge!
    m_int_16 = (1.0 - m_edge_16.float()).clamp(0.0, 1.0)
    clutter_amp = (1.0 - torch.exp(-kappa_in * d_b.float())).view(B, 1, 1, 1) * 0.45
    interior_noise = torch.randn_like(y16)
    interior_smooth = 0.5 * interior_noise + 0.5 * F.avg_pool2d(interior_noise, 3, stride=1, padding=1)
    y_out = (y_out + clutter_amp * m_int_16 * interior_smooth).clamp(-1.1, 1.1)
    y_out = torch.where(drop_m.view(B, 1, 1, 1), torch.zeros_like(y_out), y_out)
    return y_out, (~drop_m) & (~blur_m)


def _sample_region_indices(mask_hw: torch.Tensor, n_pts: int) -> torch.Tensor:
    """Sample pixel indices (B, n_pts) proportionally to detached spatial weights."""
    B = mask_hw.shape[0]
    probs = mask_hw.detach().float().flatten(1).clamp_min(1e-4)
    probs = probs / probs.sum(dim=1, keepdim=True)
    return torch.multinomial(probs, n_pts, replacement=True)


def _gather_chw(feat_bchw: torch.Tensor, idx_bn: torch.Tensor) -> torch.Tensor:
    """Gather (B, N, C) differentiable vectors from (B, C, H, W) at spatial flat indices idx_bn."""
    B, C = feat_bchw.shape[:2]
    flat = feat_bchw.flatten(2).transpose(1, 2)  # (B, HW, C)
    return torch.gather(flat, 1, idx_bn.unsqueeze(-1).expand(-1, -1, C))


def _edge_stats_maps(rgb01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable Oklab L, gradient magnitude, and structure-tensor coherence maps (B, 1, H, W)."""
    oklab = rgb_to_oklab(rgb01.float())
    L = oklab[:, 0:1]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      device=L.device, dtype=torch.float32).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    lp = F.pad(L, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(lp, kx)
    gy = F.conv2d(lp, ky)
    gmag = (gx.square() + gy.square() + 1e-10).sqrt()

    def _b3(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)

    jxx, jxy, jyy = _b3(gx * gx), _b3(gx * gy), _b3(gy * gy)
    tr = jxx + jyy
    disc = ((jxx - jyy).square() + 4.0 * jxy.square()).clamp_min(1e-12).sqrt()
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc).clamp_min(0.0)
    coh = (lam1 - lam2) / (lam1 + lam2 + 1e-6)
    return oklab, gmag, coh


class _DualRegionSWDCritic:
    """High-t S10-BF16 critic supporting standard (B0/B1) OR Boundary/Interior dual distribution matching (P2)."""

    def __init__(self, *, dual_region: bool = False, device: str = "cuda"):
        self.dual_region = dual_region
        self.device = device
        self.pixel = PixelBridgeV28(device=device)
        self.swd = MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_V30 + 505).to(device).eval().requires_grad_(False)
        gen = torch.Generator(device=device).manual_seed(SEED_V30 + 506)
        self.p_edge_desc = torch.linalg.qr(torch.randn(2, 32, device=device, generator=gen), mode="reduced").Q
        self.p_int_ok = torch.linalg.qr(torch.randn(4, 32, device=device, generator=gen), mode="reduced").Q

    def set_moment_scale(self, z_samples: torch.Tensor) -> None:
        with torch.no_grad():
            xx = torch.cat([
                self.pixel.encode(z_samples[i:i + 4].to(self.device).float(), False)[0]
                for i in range(0, len(z_samples), 4)
            ])
            self.pixel.scale = xx.std(0, unbiased=False).clamp_min(0.03)

    def loss(self, z1_hat: torch.Tensor, z1_tgt: torch.Tensor, proj: tuple[torch.Tensor, ...]) -> torch.Tensor:
        B = len(z1_hat)
        rgb_p = decode_s10(self.pixel.decoder, z1_hat, dtype=torch.bfloat16, batch=B, enable_grad=True, output_cpu=False).clamp(0.0, 1.0)
        self.pixel.layers.clear()
        with bf16_autocast(self.device):
            cur_f = self.pixel.vgg(rgb_p.float(), multi_scale=False).float()
        cur_t = tuple(F.adaptive_avg_pool2d(x, 16).float() for x in self.pixel.layers)
        self.pixel.layers.clear()
        with bf16_autocast(self.device):
            cnx_cur = self.swd.extract_tokens(rgb_p)

        with torch.no_grad():
            rgb_t = decode_s10(self.pixel.decoder, z1_tgt, dtype=torch.bfloat16, batch=B, enable_grad=False, output_cpu=False).clamp(0.0, 1.0)
            self.pixel.layers.clear()
            with bf16_autocast(self.device):
                tgt_f = self.pixel.vgg(rgb_t.float(), multi_scale=False).float()
            tgt_t = tuple(F.adaptive_avg_pool2d(x, 16).float() for x in self.pixel.layers)
            self.pixel.layers.clear()
            with bf16_autocast(self.device):
                cnx_tgt = self.swd.extract_tokens(rgb_t)

        mom_l = F.smooth_l1_loss((cur_f - tgt_f) / self.pixel.scale, torch.zeros_like(cur_f), beta=0.20)
        if not self.dual_region:
            cur_tok = tuple(x.flatten(2).transpose(1, 2) for x in cur_t)
            tgt_tok = tuple(x.flatten(2).transpose(1, 2) for x in tgt_t)
            vgg_swd = sum(((a @ p).sort(dim=1).values - (b @ p).sort(dim=1).values).abs().mean()
                          for a, b, p in zip(cur_tok, tgt_tok, proj)) / len(proj)
            cnx_swd = (
                1.1 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), cnx_tgt["rgb"].float(), self.swd.p_rgb)
                + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), cnx_tgt["s1"].float(), self.swd.p_s1)
                + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), cnx_tgt["s2"].float(), self.swd.p_s2)
                + 0.55 * sliced_wasserstein_1d(cnx_cur["s3"].float(), cnx_tgt["s3"].float(), self.swd.p_s3)
            ).mean()
            haar_l = F.l1_loss(haar_signature(rgb_p), haar_signature(rgb_t))
            return 0.25 * mom_l + 0.25 * vgg_swd + 0.32 * cnx_swd + 0.12 * haar_l

        # P2: Dual-Region Boundary (M_edge) vs Interior (M_int) Sliced-Wasserstein Distribution Matching
        with torch.no_grad():
            me_t_512, mi_t_512 = structure_tensor_edge_mask(rgb_t)
            me_p_512, mi_p_512 = structure_tensor_edge_mask(rgb_p.detach())
            me_t_64 = F.avg_pool2d(me_t_512, 8, 8)
            mi_t_64 = F.avg_pool2d(mi_t_512, 8, 8)
            me_p_64 = F.avg_pool2d(me_p_512, 8, 8)
            mi_p_64 = F.avg_pool2d(mi_p_512, 8, 8)
            idx_int_t = _sample_region_indices(mi_t_64, 512)
            idx_int_p = _sample_region_indices(mi_p_64, 512)
            idx_edg_t = _sample_region_indices(me_t_64, 512)
            idx_edg_p = _sample_region_indices(me_p_64, 512)

        ok_p, gm_p, coh_p = _edge_stats_maps(F.avg_pool2d(rgb_p.float(), 4, 4))  # 128x128 resolution for crisp gradients
        with torch.no_grad():
            ok_t, gm_t, coh_t = _edge_stats_maps(F.avg_pool2d(rgb_t.float(), 4, 4))

        # Interior: [Oklab L, a, b, scaled TV |grad L|] gathered at M_int pixels (64x64 alignment)
        int_feat_p = torch.cat([F.avg_pool2d(ok_p, 2, 2), F.avg_pool2d(gm_p, 2, 2) * 8.0], dim=1)
        int_feat_t = torch.cat([F.avg_pool2d(ok_t, 2, 2), F.avg_pool2d(gm_t, 2, 2) * 8.0], dim=1)
        l_int_oktv = sliced_wasserstein_1d(
            _gather_chw(int_feat_p, idx_int_p), _gather_chw(int_feat_t, idx_int_t), self.p_int_ok,
        ).mean()

        # Boundary: [scaled grad_mag, coherence * sqrt(grad_mag)] gathered at M_edge pixels (64x64)
        edg_feat_p = torch.cat([F.avg_pool2d(gm_p, 2, 2) * 8.0, F.avg_pool2d(coh_p * gm_p.clamp_min(1e-8).sqrt(), 2, 2) * 4.0], dim=1)
        edg_feat_t = torch.cat([F.avg_pool2d(gm_t, 2, 2) * 8.0, F.avg_pool2d(coh_t * gm_t.clamp_min(1e-8).sqrt(), 2, 2) * 4.0], dim=1)
        l_edg_geom = sliced_wasserstein_1d(
            _gather_chw(edg_feat_p, idx_edg_p), _gather_chw(edg_feat_t, idx_edg_t), self.p_edge_desc,
        ).mean()

        # Multi-scale interior/edge VGG & ConvNeXt Patch-SWD weighted at 16x16 resolution
        with torch.no_grad():
            me_t_16 = F.avg_pool2d(me_t_64, 4, 4)
            mi_t_16 = F.avg_pool2d(mi_t_64, 4, 4)
            me_p_16 = F.avg_pool2d(me_p_64, 4, 4)
            mi_p_16 = F.avg_pool2d(mi_p_64, 4, 4)
            idx16_it = _sample_region_indices(mi_t_16, 128)
            idx16_ip = _sample_region_indices(mi_p_16, 128)
            idx16_et = _sample_region_indices(me_t_16, 128)
            idx16_ep = _sample_region_indices(me_p_16, 128)

        vgg_dual = sum(
            (((_gather_chw(a, idx16_ip) @ p).sort(dim=1).values - (_gather_chw(b, idx16_it) @ p).sort(dim=1).values).abs().mean()
             + ((_gather_chw(a, idx16_ep) @ p).sort(dim=1).values - (_gather_chw(b, idx16_et) @ p).sort(dim=1).values).abs().mean())
            for a, b, p in zip(cur_t, tgt_t, proj)
        ) / (2.0 * len(proj))

        cnx_swd = (
            1.0 * sliced_wasserstein_1d(cnx_cur["rgb"].float(), cnx_tgt["rgb"].float(), self.swd.p_rgb)
            + 0.35 * sliced_wasserstein_1d(cnx_cur["s1"].float(), cnx_tgt["s1"].float(), self.swd.p_s1)
            + 0.45 * sliced_wasserstein_1d(cnx_cur["s2"].float(), cnx_tgt["s2"].float(), self.swd.p_s2)
            + 0.50 * sliced_wasserstein_1d(cnx_cur["s3"].float(), cnx_tgt["s3"].float(), self.swd.p_s3)
        ).mean()
        return 0.22 * mom_l + 0.24 * l_int_oktv + 0.22 * l_edg_geom + 0.22 * vgg_dual + 0.22 * cnx_swd


def train_v30_pcore_arm(
    arm_name: str,
    *,
    use_p1: bool,
    use_p2: bool,
    phuber_delta: float = 0.50,
    kappa_loss: float = 0.90,
    kappa_in: float = 0.85,
    lr: float = 3.0e-4,
    batch_size: int = 128,
    updates: int = 3500,
    seed_offset: int = 0,
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict:
    """Train one V30 P-Core ablation arm (B0/B1/B2/B3) on identical data & 4090 compute budget."""
    sanitize_cuda_env()
    seed_all(SEED_V30 + 100 + seed_offset)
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
    edge_cache = build_or_load_v30_edge_cache(raw_bank, device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()

    z_all = tr["z"]
    sid_all = tr["sid"].long()
    q32_all = c21["train"]["q32"]
    y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    me16_all = edge_cache["m_edge_16"]
    e_int_all = edge_cache["e_inside_all"]
    e_int_sub = edge_cache["e_inside_sub"]
    norm417_all = raw_bank["norm_417_all"]
    sub_raw417 = raw_bank["sub_raw417"]
    core_cls = [ci.cpu().long() for ci in raw_bank["core_idx_per_style"]]
    all_cls = [(sid_all == s).nonzero(as_tuple=True)[0] for s in range(5)]

    pool_c = torch.load(POOL_C_PATH, map_location="cpu", weights_only=False)
    pc_y16 = coarse_y16_lcn(pool_c["y_64"].float()).half()
    pc_q32 = pool_c["q_32"]
    pc_zreal = pool_c["z_real"]
    pc_tid = pool_c["tid"].long()
    pc_ridx = pool_c["real_idx"].long()
    pc_e_src = edge_cache["pool_c_aux"]["e_int_src"]
    pc_me16 = edge_cache["pool_c_aux"]["me16_src"]

    swd_critic = _DualRegionSWDCritic(dual_region=use_p2, device=device)
    swd_critic.set_moment_scale(torch.cat([z_all[ci[:10]] for ci in core_cls], dim=0))

    model = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device)
    n_params = model.n_params()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1.0e-4)
    params_list = list(model.parameters())

    n_pc = int(round(batch_size * 0.15))
    n_self = batch_size - n_pc
    self_counts = _build_style_counts(n_self)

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

        z1 = z_all[idx_self].to(device, non_blocking=True).float()
        tid = sid_all[idx_self].to(device, non_blocking=True)
        q32 = q32_all[idx_self].to(device, non_blocking=True).float()
        y16 = y16_all[idx_self].to(device, non_blocking=True).float()
        me16 = me16_all[idx_self].to(device, non_blocking=True).float()
        u_ex = norm417_all[idx_self].to(device, non_blocking=True).float()

        p_pick = torch.randint(0, len(pc_tid), (n_pc,))
        z1 = torch.cat([z1, pc_zreal[p_pick].to(device, non_blocking=True).float()], dim=0)
        tid = torch.cat([tid, pc_tid[p_pick].to(device, non_blocking=True)], dim=0)
        q32 = torch.cat([q32, pc_q32[p_pick].to(device, non_blocking=True).float()], dim=0)
        y16 = torch.cat([y16, pc_y16[p_pick].to(device, non_blocking=True).float()], dim=0)
        me16 = torch.cat([me16, pc_me16[p_pick].to(device, non_blocking=True).float()], dim=0)
        u_ex = torch.cat([u_ex, norm417_all[pc_ridx[p_pick]].to(device, non_blocking=True).float()], dim=0)

        sub_k = torch.randint(0, 8, (batch_size,))
        u_sub = sub_raw417[tid.cpu(), sub_k].to(device, non_blocking=True).float()
        u_in = torch.where((torch.rand(batch_size, 1, device=device) < 0.75), u_ex, u_sub)

        if use_p1:
            # Draw random simulated source interior energy for self-paired rows; real source for Pool C
            sim_src_idx = torch.randint(0, len(e_int_all), (n_self,))
            e_src_b = torch.cat([e_int_all[sim_src_idx], pc_e_src[p_pick]], dim=0).to(device, non_blocking=True)
            e_tgt_b = torch.cat([e_int_all[idx_self], e_int_sub[pc_tid[p_pick], sub_k[n_self:]]], dim=0).to(device, non_blocking=True)
            d_b = compute_interior_relaxation_db(e_src_b, e_tgt_b)
            y16_aug, y16_clean_m = augment_y16_with_p1_clutter(y16, me16, d_b, drop_prob=0.35, kappa_in=kappa_in)
            q_noise = 0.06 + (1.0 - torch.exp(-0.75 * d_b)).view(batch_size, 1, 1, 1) * (1.0 - me16) * 0.14
            q32_aug = q32 + q_noise * torch.randn_like(q32)
        else:
            d_b = torch.zeros(batch_size, device=device)
            # Legacy uniform drop/blur
            r = torch.rand(batch_size, device=device)
            dm, bm = (r < 0.20), ((r >= 0.20) & (r < 0.40))
            yb = F.avg_pool2d(y16, 3, stride=1, padding=1)
            y16_aug = torch.where(dm.view(-1, 1, 1, 1), torch.zeros_like(y16), torch.where(bm.view(-1, 1, 1, 1), yb, y16))
            y16_aug = (y16_aug * (0.85 + 0.30 * torch.rand(batch_size, 1, 1, 1, device=device)) + 0.03 * torch.randn_like(y16_aug)).clamp(-1.1, 1.1)
            y16_aug = torch.where(dm.view(-1, 1, 1, 1), torch.zeros_like(y16_aug), y16_aug)
            y16_clean_m = (~dm) & (~bm)
            q32_aug = q32 + 0.06 * torch.randn_like(q32)
        q32_aug = q32_aug - q32_aug.mean(dim=(2, 3), keepdim=True)

        ds = torch.rand(batch_size, device=device) < 0.15
        dc = torch.rand(batch_size, device=device) < 0.30
        lscale = torch.where(dc, torch.zeros(batch_size, device=device), 0.25 + 0.75 * torch.rand(batch_size, device=device))
        gamma_b = torch.where(torch.rand(batch_size, device=device) < 0.40,
                              torch.ones(batch_size, device=device),
                              0.15 + 0.85 * torch.rand(batch_size, device=device))

        z0 = torch.randn_like(z1)
        tau = torch.rand(batch_size, device=device)
        zt = (1.0 - tau).view(batch_size, 1, 1, 1) * z0 + tau.view(batch_size, 1, 1, 1) * z1
        target_v = z1 - z0

        opt.zero_grad(set_to_none=True)
        with bf16_autocast(device):
            pred_v = model(zt, y16_aug, q32_aug, tid, u_in, tau,
                           drop_style=ds, drop_content=dc, layout_scale=lscale, gamma=gamma_b)
            phuber = _pseudo_huber_velocity(pred_v, target_v, delta=phuber_delta)
            z1_hat = (zt + (1.0 - tau).view(batch_size, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
            y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
            w_st = (tau > 0.25).float() * (~dc).float() * y16_clean_m.float() * (gamma_b > 0.75).float()
            if use_p1:
                abs_diff = (y16_hat - y16).abs()
                st_edge = (abs_diff * me16).sum(dim=(1, 2, 3)) / me16.sum(dim=(1, 2, 3)).clamp_min(1.0)
                y4_h = F.avg_pool2d(y16_hat, 4, 4)
                y4_t = F.avg_pool2d(y16, 4, 4)
                st_coarse = (y4_h - y4_t).abs().mean(dim=(1, 2, 3))
                mi16 = (1.0 - me16).clamp(0.0, 1.0)
                rel_w = torch.exp(-kappa_loss * d_b)
                st_int = rel_w * (abs_diff * mi16).sum(dim=(1, 2, 3)) / mi16.sum(dim=(1, 2, 3)).clamp_min(1.0)
                st_per_sample = 0.65 * st_edge + 0.35 * st_coarse + 0.45 * st_int
            else:
                st_per_sample = (y16_hat - y16).abs().mean(dim=(1, 2, 3))
            st_loss = (st_per_sample * w_st).sum() / w_st.sum().clamp_min(1.0)
            loss_main = phuber + 0.10 * st_loss

        loss_main.backward()

        pix_val = 0.0
        if step % 2 == 0:
            hi_idx = ((tau >= 0.55) & (tau <= 0.95) & (~dc)).nonzero().flatten()
            if len(hi_idx) >= 2:
                pick = hi_idx[:6]
                g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
                opt.zero_grad(set_to_none=True)

                pg_s = torch.Generator(device=device).manual_seed(SEED_V30 + 7000 + step)
                proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q for c in (64, 128, 256))
                with bf16_autocast(device):
                    pv_hi = model(zt[pick], y16_aug[pick], q32_aug[pick], tid[pick], u_in[pick], tau[pick],
                                  drop_style=ds[pick], drop_content=dc[pick], layout_scale=lscale[pick], gamma=gamma_b[pick])
                    z1_hi = (zt[pick] + (1.0 - tau[pick]).view(-1, 1, 1, 1) * pv_hi.float()).clamp(-5.5, 5.5)
                l_pix = swd_critic.loss(z1_hi, z1[pick], proj)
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
        del model, opt, swd_critic, ema
        gc.collect()
        torch.cuda.empty_cache()
        return {"arm": arm_name, "params": n_params, "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min}

    atomic_save(
        {"ema": ema.state_dict(), "step": updates, "params": n_params, "use_gamma": True,
         "normalize_u": True, "use_p1": use_p1, "use_p2": use_p2, "phuber_delta": phuber_delta},
        ckpt_p,
    )
    del model, opt, swd_critic, ema
    gc.collect()
    torch.cuda.empty_cache()

    evals = eval_v30_pcore_levels(arm_name, ckpt_p, device=device)
    rep = {
        "updated_utc": utc(),
        "arm": arm_name,
        "params": n_params,
        "use_p1": use_p1,
        "use_p2": use_p2,
        "phuber_delta": phuber_delta,
        "updates": updates,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "ckpt": str(ckpt_p),
        "levels": evals,
    }
    save_json(rep_p, rep)
    print(f"[{arm_name} DONE] train={elapsed_min}m vram={vram_gb:.2f}GB -> {rep_p}", flush=True)
    return rep


@torch.no_grad()
def eval_v30_pcore_levels(
    arm_name: str,
    pcore_ckpt: Path,
    *,
    levels: tuple[float, ...] = (0.75, 0.85, 1.00, 1.25, 1.50),
    device: str = "cuda",
) -> dict:
    """Full 750 canonical measurement on V30 P-Core arm across key operating points (coupled draft_lambda)."""
    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pc_saved = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_saved["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    c64_750 = ts["c_64"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    draft_cache: dict[float, torch.Tensor] = {}
    out = {}
    for s_val in levels:
        lvl_tag = f"s{int(round(s_val*100)):03d}"
        full_tag = f"{arm_name}_{lvl_tag}"
        m_dir = OUT / "measured" / full_tag
        if not (m_dir / "summary_v30.json").exists():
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
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                ti = tid_750[sl].to(device)
                u_st = match_raw_k8_submode(d16_750[sl].to(device).float(), ti, raw_bank)
                ze = ze_pool[sl].to(device).float() if ze_pool is not None else None
                zo = integrate_pcore_trajectory(
                    pcore, ze, eps_750[sl].to(device).float(),
                    y16_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                    ti, u_st, steps=6, solver="dpm2m", **kw,
                )
                writer.write_batch(zo, tasks[sl])
            writer.finalize(arm=full_tag, s=s_val, schedule=kw)
            summary = run_measure_subprocess(OUT / "raw" / full_tag, m_dir, arm_name=full_tag, device=device)
            save_json(m_dir / "summary_v30.json", summary)
        summary = read_json(m_dir / "summary_v30.json")
        c = summary["cross600"]
        pt = {k[:3]: round(v["csd_top1"] * 100, 1) for k, v in summary.get("per_target_cross120", {}).items()}
        pt_s = {k[:3]: round(v["dino_s"], 3) for k, v in summary.get("per_target_cross120", {}).items()}
        out[lvl_tag] = {
            "csd_top1": round(c["csd_top1"], 4),
            "dino_s": round(c["dino_s"], 4),
            "dino_c": round(c["dino_c"], 4),
            "clip_s": round(c["clip_s"], 4),
            "lpips": round(c["lpips"], 4),
            "same150_top1": round(summary["same150"]["csd_top1"], 4),
            "same150_dino_c": round(summary["same150"]["dino_c"], 4),
            "per_tgt_top1": pt,
            "per_tgt_dino_s": pt_s,
        }
        print(
            f"[V30 EVAL] {full_tag:26s} | C={c['dino_c']:.4f} S={c['dino_s']:.4f} "
            f"Top1={c['csd_top1']*100:5.2f}% LP={c['lpips']:.4f} Same={summary['same150']['csd_top1']*100:5.1f}% "
            f"| S_by_tgt:{pt_s}",
            flush=True,
        )

    del ecore, pcore, dec
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_p12_suite(arms: str = "B0,B1,B2,B3", updates: int = 3500, smoke: bool = False, device: str = "cuda") -> dict:
    cfgs = {
        "B0": ("B0_BaseDelta050", dict(use_p1=False, use_p2=False, seed_offset=1)),
        "B1": ("B1_P1_IntRelease", dict(use_p1=True, use_p2=False, seed_offset=2)),
        "B2": ("B2_P2_DualDistSWD", dict(use_p1=False, use_p2=True, seed_offset=3)),
        "B3": ("B3_P1P2_Full", dict(use_p1=True, use_p2=True, seed_offset=4)),
    }
    selected = [a.strip() for a in arms.split(",") if a.strip()]
    out = {}
    for k in selected:
        name, kw = cfgs[k]
        out[k] = train_v30_pcore_arm(name, updates=updates, smoke_steps=(8 if smoke else 0), device=device, **kw)

    if not smoke and "B0" in out:
        ci_vs_b0 = {}
        r_b0 = read_json(OUT / "measured/B0_BaseDelta050_s085/eval.json")["rows"]
        for k in selected:
            if k == "B0":
                continue
            arm_name = cfgs[k][0]
            r_k = read_json(OUT / f"measured/{arm_name}_s085/eval.json")["rows"]
            ci_vs_b0[f"{k}_minus_B0_s085"] = paired_cluster_ci(r_k, r_b0)
        summary = {"updated_utc": utc(), "arms": out, "paired_bootstrap_s085_vs_B0": ci_vs_b0}
        save_json(OUT / "p12_ablation_summary.json", summary)
        print(f"[V30 P1+P2 SUITE DONE] -> {OUT / 'p12_ablation_summary.json'}", flush=True)
        return summary
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="V30 Phase P1+P2: 4-Arm P-Core Boundary/Interior Decoupling Ablation")
    ap.add_argument("--arms", default="B0,B1,B2,B3")
    ap.add_argument("--updates", type=int, default=3500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_p12_suite(arms=args.arms, updates=args.updates, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
