"""Build V31 Data Assets (Zero Referee Leakage):
1. pool_C_v31_5style.pt: 5,000 curated cross-style -> real museum painting pairs (1,000 per style x 5 styles).
2. rcsm_region_bank.pt: K=8 sub-school x J=32 semantic-region (Q32 key, 16D local style stats) bank from train_4400.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.v20.slf_flow import coarse_y16_lcn, project_latent_y16_lcn
from exp.v20.submode_patchswd import _kmeans_unit
from exp.v21.stiefel_ref_cache import stiefel_polar_quotient
from exp.v27_mainline.rollout_refine import FrozenVGG16Rollout
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.referee_free import latent_luma_lcn_dist
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import assert_vram_budget, atomic_save
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase2_tune import default_knob_schedule, integrate_pcore_trajectory
from exp.v30_decoupled.p0_diagnose import structure_tensor_edge_mask
from exp.v30_decoupled.p12_train import _edge_stats_maps
from exp.v31_editflow import ECORE_CKPT, OUT, SEED_V31, V29_PCORE_CKPT
from src.utils import decode_s10, load_s10_decoder
from src.utils._local_eval_refs import load_dino_model
from src.utils.runtime import bf16_autocast, sanitize_cuda_env, seed_all
from src.utils.structure import dwt2_haar, extract_whitened_dino_layout, rgb_to_gray, rgb_to_oklab, rgb_to_structure_64


def extract_patch16_style_stats(rgb01: torch.Tensor) -> torch.Tensor:
    """Zero-parameter 16x16 local style descriptor (B, 16, 16, 16):
    [oklab mean(3), oklab std(3), grad_mag(2), coh(1), m_edge(1), haar_4ch(4), chroma_sat(2)].
    """
    x = rgb01.float().clamp(0.0, 1.0)
    ok, gm, coh = _edge_stats_maps(F.avg_pool2d(x, 2, 2))  # 256x256
    me512, _ = structure_tensor_edge_mask(x)
    me256 = F.avg_pool2d(me512, 2, 2)

    p = 16  # 256 / 16 = 16x16 grid
    ok_mean = F.avg_pool2d(ok, p, p)
    ok_sq = F.avg_pool2d(ok.square(), p, p)
    ok_std = (ok_sq - ok_mean.square()).clamp_min(1e-8).sqrt()

    gm_mean = F.avg_pool2d(gm, p, p)
    gm_std = (F.avg_pool2d(gm.square(), p, p) - gm_mean.square()).clamp_min(1e-8).sqrt()
    coh_mean = F.avg_pool2d(coh, p, p)
    me_mean = F.avg_pool2d(me256, p, p)

    ll, lh, hl, hh = dwt2_haar(ok[:, 0:1])  # 128x128
    h_stack = torch.cat([ll.abs(), lh.abs(), hl.abs(), hh.abs()], dim=1)
    haar_16 = F.avg_pool2d(h_stack, 8, 8)

    chroma = (ok[:, 1:2].square() + ok[:, 2:3].square()).clamp_min(1e-8).sqrt()
    c_mean = F.avg_pool2d(chroma, p, p)
    c_std = (F.avg_pool2d(chroma.square(), p, p) - c_mean.square()).clamp_min(1e-8).sqrt()
    return torch.cat([ok_mean, ok_std, gm_mean, gm_std, coh_mean, me_mean, haar_16, c_mean, c_std], dim=1)


@torch.no_grad()
def build_or_load_rcsm_region_bank(raw_bank: dict, *, j_regions: int = 32, device: str = "cuda") -> dict:
    """Build (5 styles, 8 sub-schools, 32 semantic regions) (k_proto 32D, m_proto 16D) bank from train_4400."""
    out_p = OUT / "cache/rcsm_region_bank.pt"
    if out_p.exists():
        return torch.load(out_p, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    z_all = tr["z"]
    sid_all = tr["sid"].long()
    d16_all = tr["dino_16"].float()
    q32_all = c21["train"]["q32"].float()
    sub_scene = raw_bank["sub_scene"].to(device).float()

    dec = load_s10_decoder(device)
    N = len(z_all)
    stats_list, sub_k_list = [], []
    for st in range(0, N, 64):
        sl = slice(st, min(st + 64, N))
        rgb = decode_s10(dec, z_all[sl].to(device).float(), batch=64, output_cpu=False).clamp(0.0, 1.0)
        st16 = extract_patch16_style_stats(rgb)  # (B, 16, 16, 16)
        sc = F.normalize(F.avg_pool2d(d16_all[sl].to(device), 4).flatten(1), dim=-1)
        sk = torch.einsum("bd,bkd->bk", sc, sub_scene[sid_all[sl].to(device)]).argmax(dim=1)
        stats_list.append(st16.cpu().half())
        sub_k_list.append(sk.cpu())

    del dec
    gc.collect()
    torch.cuda.empty_cache()

    st16_all = torch.cat(stats_list, 0).float()  # (4400, 16, 16, 16)
    sub_k_all = torch.cat(sub_k_list, 0)
    m_mean = st16_all.mean(dim=(0, 2, 3), keepdim=True)
    m_std = st16_all.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp_min(1e-3)
    st16_norm = (st16_all - m_mean) / m_std

    k_proto = torch.zeros(5, 8, j_regions, 32, dtype=torch.float32)
    m_proto = torch.zeros(5, 8, j_regions, 16, dtype=torch.float32)
    m_global = torch.zeros(5, 8, 16, dtype=torch.float32)

    for s in range(5):
        for k in range(8):
            idx = ((sid_all == s) & (sub_k_all == k)).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                idx = (sid_all == s).nonzero(as_tuple=True)[0]
            qk = F.normalize(q32_all[idx].permute(0, 2, 3, 1).reshape(-1, 32), dim=-1)
            mk = st16_norm[idx].permute(0, 2, 3, 1).reshape(-1, 16)
            m_global[s, k] = mk.mean(dim=0)
            if len(qk) > 4096:
                g = torch.Generator().manual_seed(SEED_V31 + s * 100 + k)
                sub_sel = torch.randperm(len(qk), generator=g)[:4096]
                qk_sub, mk_sub = qk[sub_sel], mk[sub_sel]
            else:
                qk_sub, mk_sub = qk, mk
            _, labels = _kmeans_unit(qk_sub, k=j_regions, iters=25, seed=SEED_V31 + s * 10 + k)
            for j in range(j_regions):
                mask = labels == j
                if mask.any():
                    k_proto[s, k, j] = F.normalize(qk_sub[mask].mean(dim=0), dim=-1)
                    m_proto[s, k, j] = mk_sub[mask].mean(dim=0)
                else:
                    k_proto[s, k, j] = F.normalize(qk_sub.mean(dim=0), dim=-1)
                    m_proto[s, k, j] = mk_sub.mean(dim=0)

    payload = {
        "j_regions": j_regions,
        "k_proto": k_proto.half(),
        "m_proto": m_proto.half(),
        "m_global": m_global.half(),
        "m_mean": m_mean.squeeze(0),
        "m_std": m_std.squeeze(0),
        "sub_k_train": sub_k_all,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    atomic_save(payload, out_p)
    print(f"[V31 RCSM Bank] Built (5, 8, {j_regions}) in {payload['wall_sec']:.1f}s -> {out_p}", flush=True)
    return payload


def _choose_contrast_proxy_styles(sid: int) -> tuple[int, int]:
    """Select 2 distinct structure-preserving contrast source styles per target style sid."""
    if sid in (2, 4):  # Minimalism or Ukiyo_e: feed painterly shading/texture from Impressionism (1) & Rococo (3)
        return (1, 3)
    return ((sid + 1) % 5, (sid + 4) % 5)


@torch.no_grad()
def build_or_load_5style_pool_c(keep_per_style: int = 1000, device: str = "cuda") -> dict:
    """Build 5,000 curated cross-style -> real museum painting pairs across ALL 5 styles (~7 min on 4090)."""
    out_p = OUT / "cache/pool_C_v31_5style.pt"
    if out_p.exists():
        ck = torch.load(out_p, map_location="cpu", weights_only=False)
        if len(ck["tid"]) == 5 * keep_per_style:
            return ck

    sanitize_cuda_env()
    seed_all(SEED_V31 + 10)
    t0 = time.monotonic()

    raw_bank = build_or_load_raw_k8_bank(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()

    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pc_saved = torch.load(V29_PCORE_CKPT, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_saved["ema"], strict=True)

    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)
    vgg = FrozenVGG16Rollout().to(device).eval().requires_grad_(False)

    # Candidate pairs: every real train image (4,400) x 2 contrast styles = 8,800 candidates
    N_real = len(tr["z"])
    real_idx_cands = torch.arange(N_real, dtype=torch.long).repeat_interleave(2)
    real_sid_cands = tr["sid"].long()[real_idx_cands]
    src_proxy_sid = torch.tensor([s for sid in tr["sid"].tolist() for s in _choose_contrast_proxy_styles(int(sid))], dtype=torch.long)

    z_all = tr["z"]
    q32_all = c21["train"]["q32"]
    d16_all = tr["dino_16"]
    c64_all = tr["c_64"]
    y16_all = coarse_y16_lcn(tr["y_64"].float())
    kw_s100 = default_knob_schedule(1.00, use_gamma=True)

    gen = torch.Generator().manual_seed(SEED_V31 + 20)
    z_syn_l, gsim_l, lcn_l = [], [], []
    bs = 32
    for st in range(0, len(real_idx_cands), bs):
        sl = slice(st, min(st + bs, len(real_idx_cands)))
        ri = real_idx_cands[sl]
        sp_sid = src_proxy_sid[sl].to(device)
        zr = z_all[ri].to(device).float()
        ep = torch.randn(zr.shape, generator=gen).to(device).float()
        ze = ecore(zr, c64_all[ri].to(device).float(), q32_all[ri].to(device).float(),
                   sp_sid, torch.ones(len(ri), device=device), raw_stats, priors, noise=ep)
        u_st = match_raw_k8_submode(d16_all[ri].to(device).float(), sp_sid, raw_bank)
        z_syn = integrate_pcore_trajectory(
            pcore, ze, ep, y16_all[ri].to(device).float(), q32_all[ri].to(device).float(),
            sp_sid, u_st, steps=4, solver="dpm2m", **kw_s100,
        )
        rgb_real = decode_s10(dec, zr, batch=16, dtype=torch.bfloat16, output_cpu=False).clamp(0.0, 1.0)
        rgb_syn = decode_s10(dec, z_syn, batch=16, dtype=torch.bfloat16, output_cpu=False).clamp(0.0, 1.0)
        with bf16_autocast(device):
            r42_r = vgg.forward_gray_r42(rgb_real)
            r42_s = vgg.forward_gray_r42(rgb_syn)
        a16 = F.normalize(F.adaptive_avg_pool2d(r42_r.float(), 16).flatten(2), dim=1)
        b16 = F.normalize(F.adaptive_avg_pool2d(r42_s.float(), 16).flatten(2), dim=1)
        gs = F.smooth_l1_loss(torch.bmm(b16.transpose(1, 2), b16), torch.bmm(a16.transpose(1, 2), a16),
                              beta=0.05, reduction="none").mean(dim=(1, 2))
        lc = latent_luma_lcn_dist(z_syn, zr, w_luma, b_luma)
        z_syn_l.append(z_syn.cpu().half())
        gsim_l.append(gs.cpu())
        lcn_l.append(lc.cpu())
        if ((st // bs) % 40 == 0) or (sl.stop == len(real_idx_cands)):
            print(f"[5-Style Pool C Stage 1] {sl.stop}/{len(real_idx_cands)} elapsed={time.monotonic()-t0:.0f}s", flush=True)

    del pcore, vgg
    gc.collect()
    torch.cuda.empty_cache()

    z_syn_all = torch.cat(z_syn_l, 0)
    gsim_all = torch.cat(gsim_l, 0)
    lcn_all = torch.cat(lcn_l, 0)
    geom_err = gsim_all + 0.08 * lcn_all

    kept_pos = []
    for s in range(5):
        m = (real_sid_cands == s).nonzero().flatten()
        best = geom_err[m].topk(min(keep_per_style, len(m)), largest=False).indices
        kept_pos.append(m[best])
    kept = torch.cat(kept_pos, 0)

    k_ridx = real_idx_cands[kept]
    k_tid = tr["sid"].long()[k_ridx]
    k_src_sid = src_proxy_sid[kept]
    k_zsyn = z_syn_all[kept]
    k_zreal = z_all[k_ridx].half()

    dino = load_dino_model(device=device)
    W_stiefel = c21["W_stiefel"]
    q32_l, d16_l, c64_l, y16_l, ze75_l, ze100_l = [], [], [], [], [], []
    eps_d = torch.randn(k_zsyn.shape, generator=torch.Generator().manual_seed(SEED_V31 + 30))

    for st in range(0, len(kept), 32):
        sl = slice(st, min(st + 32, len(kept)))
        zs = k_zsyn[sl].to(device).float()
        ti = k_tid[sl].to(device)
        rgb = decode_s10(dec, zs, batch=16, dtype=torch.bfloat16, output_cpu=False).clamp(0.0, 1.0)
        cb = rgb_to_structure_64(rgb).float()
        y64b = F.avg_pool2d(rgb_to_gray(rgb), kernel_size=8, stride=8)
        y16b = coarse_y16_lcn(y64b)
        db = extract_whitened_dino_layout(dino, rgb, batch=16, device=device).to(device).float()
        qb = stiefel_polar_quotient(db, W_stiefel).to(device).float()

        ep = eps_d[sl].to(device).float()
        ze75 = ecore(zs, cb, qb, ti, torch.full((len(zs),), 0.75, device=device), raw_stats, priors, noise=ep)
        ze100 = ecore(zs, cb, qb, ti, torch.ones(len(zs), device=device), raw_stats, priors, noise=ep)

        q32_l.append(qb.cpu().half())
        d16_l.append(db.cpu().half())
        c64_l.append(cb.cpu().half())
        y16_l.append(y16b.cpu().half())
        ze75_l.append(ze75.cpu().half())
        ze100_l.append(ze100.cpu().half())

    del dino, ecore, dec
    gc.collect()
    torch.cuda.empty_cache()

    payload = {
        "keep_per_style": keep_per_style,
        "real_idx": k_ridx,
        "tid": k_tid,
        "src_proxy_sid": k_src_sid,
        "z_syn": k_zsyn,
        "z_real": k_zreal,
        "q_32": torch.cat(q32_l, 0),
        "d_16": torch.cat(d16_l, 0),
        "c_64": torch.cat(c64_l, 0),
        "y_16": torch.cat(y16_l, 0),
        "ze_75": torch.cat(ze75_l, 0),
        "ze_100": torch.cat(ze100_l, 0),
        "gray_sim_err": gsim_all[kept],
        "lcn_err": lcn_all[kept],
        "wall_sec": round(time.monotonic() - t0, 2),
        "peak_vram_gb": round(assert_vram_budget(device=device, tag="v31_pool_c"), 3),
    }
    atomic_save(payload, out_p)
    print(f"[V31 5-Style Pool C DONE] N={len(k_tid)} (1k/style) err={float(geom_err[kept].mean()):.4f} in {payload['wall_sec']:.1f}s -> {out_p}", flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Build V31 5-style Pool C and RCSM region bank")
    ap.add_argument("--keep-per-style", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    raw_bank = build_or_load_raw_k8_bank(device=args.device)
    build_or_load_rcsm_region_bank(raw_bank, device=args.device)
    build_or_load_5style_pool_c(keep_per_style=args.keep_per_style, device=args.device)


if __name__ == "__main__":
    main()
