"""V30 Phase P0 (~15-20m on 4090): 4 Complete Diagnostic Tables Before P1+P2 Training.

1. Unified Full Cross600 Per-Style Breakdown (V29_Final refreshed s060/s075/s085/s100/s150 vs V20_D2)
   + Full Same150 Retention Table (CSD Top-1, DINO-C, DINO-S, LPIPS, RGB MAE across s=0.00..1.50).
2. Q32 6-Arm Causal Ablation: tau0 in {0.75, 0.0} x Q32 in {correct, zero, shuffled} (plus tau0=0.0 gamma=1.0).
3. Pseudo-Huber Down-Weighting Audit on frozen PStar_seed0: |r|/delta (delta=0.05) across t x style x Haar/Edge bands.
4. Real Cold End-to-End RGB->RGB Latency Breakdown (SD-VAE Encoder + DINOv2 + Gen + S10B) on 4090 (b=1 & b=16).
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image

if not hasattr(np, "_core") and hasattr(np, "core"):
    sys.modules.setdefault("numpy._core", np.core)
    for _sub in ("multiarray", "umath", "numeric", "_multiarray_umath"):
        if hasattr(np.core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(np.core, _sub))

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import coarse_y16_lcn, project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle.debug_midrange_probes import FastProbeScorer, _laplacian_hf_energy, _run_pcore_batch
from exp.v29_biglittle.pcore_model import PCoreSLFUNet
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase2_tune import default_knob_schedule
from exp.v30_decoupled import ECORE_CKPT, OUT, PCORE_CKPT, SD0_VAE_DIR, SEED_V30, STYLES, V29_OUT
from src.utils import decode_s10, load_s10_decoder, reference_bank
from src.utils._local_eval_refs import load_dino_model
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import REPO as ROOT, bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import dwt2_haar, rgb_to_gray, rgb_to_oklab


def structure_tensor_edge_mask(
    rgb01: torch.Tensor,
    *,
    sigma_smooth: float = 2.0,
    alpha: float = 14.0,
    beta: float = 0.65,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-parameter differentiable multi-scale structure-tensor M_edge and M_int masks on Oklab L."""
    L = rgb_to_oklab(rgb01.float())[:, 0:1]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      device=L.device, dtype=torch.float32).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2).contiguous()
    lp = F.pad(L, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(lp, kx)
    gy = F.conv2d(lp, ky)

    k_sz = int(2 * round(2.0 * sigma_smooth) + 1)
    coords = torch.arange(k_sz, device=L.device, dtype=torch.float32) - (k_sz - 1) * 0.5
    g1d = torch.exp(-0.5 * (coords / sigma_smooth) ** 2)
    g2d = (g1d[:, None] * g1d[None, :])
    g2d = (g2d / g2d.sum()).view(1, 1, k_sz, k_sz)
    pad = k_sz // 2

    def _blur(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), g2d)

    jxx = _blur(gx * gx)
    jxy = _blur(gx * gy)
    jyy = _blur(gy * gy)
    tr = jxx + jyy
    disc = ((jxx - jyy).square() + 4.0 * jxy.square()).clamp_min(1e-12).sqrt()
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc).clamp_min(0.0)
    coherence = (lam1 - lam2) / (lam1 + lam2 + 1e-6)
    strength = lam1.clamp_min(1e-12).sqrt()
    m_edge = torch.sigmoid(alpha * strength * coherence - beta)
    return m_edge, 1.0 - m_edge


def _load_rgb_u8_dict(raw_dir: Path, want_ids: set[str]) -> dict[str, torch.Tensor]:
    meta = read_json(raw_dir / "meta.json")
    out: dict[str, torch.Tensor] = {}
    for entry in meta["batches"]:
        if not any(tid in want_ids for tid in entry["ids"]):
            continue
        pl = torch.load(raw_dir / entry["file"], map_location="cpu", weights_only=False)
        for tid_s, im in zip(pl["ids"], pl["rgb_u8"]):
            if tid_s in want_ids:
                out[tid_s] = im
    return out


@torch.no_grad()
def compute_table1_unified_and_same150(tasks: list[dict], src_feats: dict, device: str = "cuda") -> dict:
    """Table 1: Unified Cross600 5-style table + Complete Same150 Retention (DINO-C / LPIPS / RGB MAE)."""
    rd = reference_bank("cpu")["dino"]
    ref_m = read_json(ROOT / "eval_protocol/references_v1.json")["references"]
    ref_stems = [[r["stem"] for r in ref_m[s]] for s in STYLES]
    w_rec601 = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)

    arms_cross = [
        ("V29_s060", V29_OUT / "measured/V29_Final_seed0_s060", V29_OUT / "raw/V29_Final_seed0_s060"),
        ("V29_s075", V29_OUT / "measured/V29_Final_seed0_s075", V29_OUT / "raw/V29_Final_seed0_s075"),
        ("V29_s085", V29_OUT / "measured/V29_Final_seed0_s085", V29_OUT / "raw/V29_Final_seed0_s085"),
        ("V29_s100", V29_OUT / "measured/V29_Final_seed0_s100", V29_OUT / "raw/V29_Final_seed0_s100"),
        ("V29_s150", V29_OUT / "measured/V29_Final_seed0_s150", V29_OUT / "raw/V29_Final_seed0_s150"),
        ("V20_D2", ROOT / "runs/v20/measured/V20_D2_core_slf_bal", ROOT / "runs/v20/raw/V20_D2_core_slf_bal"),
    ]
    cross_ids = [t["task_id"] for t in tasks if t["source_style_id"] != t["target_style_id"]]
    cross_set = set(cross_ids)

    cross_table = {}
    for label, m_dir, raw_dir in arms_cross:
        rows = [r for r in read_json(m_dir / "eval.json")["rows"] if r["is_cross"]]
        ft = torch.load(m_dir / "features.pt", map_location="cpu", weights_only=False)
        id2d = {tid: ft["dino"][i] for i, tid in enumerate(ft["task_ids"])}
        u8_map = _load_rgb_u8_dict(raw_dir, cross_set)
        by_t: dict[str, list[dict]] = defaultdict(list)

        for st in range(0, len(rows), 64):
            sl = rows[st:st + 64]
            tids = [r["task_id"] for r in sl]
            g = torch.stack([u8_map[tid] for tid in tids]).to(device).float() / 255.0
            gs = torch.stack([src_feats["raw_rgb"][r["src_stem"]] for r in sl]).to(device).float()
            yg = (g * w_rec601).sum(1, keepdim=True)
            ys = (gs * w_rec601).sum(1, keepdim=True)
            hf = (_laplacian_hf_energy(yg) / _laplacian_hf_energy(ys).clamp_min(1e-7)).sqrt().cpu().numpy()
            a0 = yg.flatten(1) - yg.flatten(1).mean(1, keepdim=True)
            b0 = ys.flatten(1) - ys.flatten(1).mean(1, keepdim=True)
            lc = ((a0 * b0).mean(1) / (a0.std(1).clamp_min(1e-6) * b0.std(1).clamp_min(1e-6))).cpu().numpy()

            for i, r in enumerate(sl):
                ts = int(r["tgt_style_id"])
                df = id2d[r["task_id"]]
                sim = (df @ rd[ts].T).clone()
                stems_s = ref_stems[ts]
                if r["src_stem"] in stems_s:
                    sim[stems_s.index(r["src_stem"])] = -1e9
                top5 = float(sim.topk(5).values.mean())
                by_t[r["tgt_style"]].append({
                    "dino_c": float(r["dino_c"]), "dino_s": float(r["dino_s"]), "top5": top5,
                    "top1": float(r["target_top1"]), "clip_s": float(r["clip_s"]), "lpips": float(r["lpips"]),
                    "luma_corr": float(lc[i]), "hf_ratio": float(hf[i]),
                })

        def _mean_blk(items: list[dict]) -> dict:
            return {k: round(float(np.mean([x[k] for x in items])), 4) for k in items[0]}

        all_items = [x for s in STYLES for x in by_t[s]]
        cross_table[label] = {"overall": _mean_blk(all_items), "per_tgt_style": {s: _mean_blk(by_t[s]) for s in STYLES}}

    # Complete Same150 Retention across ALL 10 V29_Final seed0 levels
    same_ids = {t["task_id"] for t in tasks if t["source_style_id"] == t["target_style_id"]}
    same_table = {}
    for lvl in ("s000", "s025", "s040", "s060", "s075", "s085", "s100", "s125", "s135", "s150"):
        m_dir = V29_OUT / "measured" / f"V29_Final_seed0_{lvl}"
        raw_dir = V29_OUT / "raw" / f"V29_Final_seed0_{lvl}"
        srows = [r for r in read_json(m_dir / "eval.json")["rows"] if not r["is_cross"]]
        u8_map = _load_rgb_u8_dict(raw_dir, same_ids)
        maes = []
        for r in srows:
            g = u8_map[r["task_id"]].float() / 255.0
            gs = src_feats["raw_rgb"][r["src_stem"]].float()
            maes.append(float((g - gs).abs().mean().item()))
        mae01 = float(np.mean(maes))
        same_table[lvl] = {
            "n": len(srows),
            "csd_top1": round(float(np.mean([r["target_top1"] for r in srows])), 4),
            "dino_c": round(float(np.mean([r["dino_c"] for r in srows])), 4),
            "dino_s": round(float(np.mean([r["dino_s"] for r in srows])), 4),
            "lpips": round(float(np.mean([r["lpips"] for r in srows])), 4),
            "rgb_mae_01": round(mae01, 4),
            "rgb_mae_255": round(mae01 * 255.0, 2),
        }
    return {"cross600": cross_table, "same150": same_table}


@torch.no_grad()
def run_q32_six_arms(
    pcore: PCoreSLFUNet,
    scorer: FastProbeScorer,
    cross_tasks: list[dict],
    c_zs: torch.Tensor,
    c_ep: torch.Tensor,
    c_y16: torch.Tensor,
    c_q32: torch.Tensor,
    c_d16: torch.Tensor,
    c_c64: torch.Tensor,
    c_tid: torch.Tensor,
    raw_bank: dict,
    ecore,
    raw_stats: torch.Tensor,
    priors: dict,
    device: str = "cuda",
) -> dict:
    """Table 2: Q32 6-Arm Causal Ablation on full Cross600 (tau in {0.75, 0.0} x Q32 in {correct, zero, shuffled}) + tau=0 gamma=1 ref."""
    gen = torch.Generator().manual_seed(SEED_V30 + 77)
    N = len(cross_tasks)
    perm = torch.randperm(N, generator=gen)
    bad = perm == torch.arange(N)
    if bad.any():
        perm[bad] = (perm[bad] + 1) % N
    q_variants = {
        "correct": c_q32,
        "zero": torch.zeros_like(c_q32),
        "shuffled": c_q32[perm],
    }

    # Draft for tau0=0.75 (s=0.85 config)
    d_chunks = []
    for st in range(0, N, 32):
        sl = slice(st, min(st + 32, N))
        d_chunks.append(ecore(
            c_zs[sl].to(device).float(), c_c64[sl].to(device).float(), c_q32[sl].to(device).float(),
            c_tid[sl].to(device), torch.full((sl.stop - sl.start,), 0.75, device=device),
            raw_stats, priors, noise=c_ep[sl].to(device).float(),
        ).cpu().half())
    ze_075 = torch.cat(d_chunks, 0)

    kw_075 = default_knob_schedule(0.85, use_gamma=True)
    kw_000_s150 = default_knob_schedule(1.50, use_gamma=True)
    # Extra diagnostic: tau=0.0 with gamma=1.0, lscale=1.0 so Q32 isn't damped by gamma=0.25
    kw_000_g100 = dict(tau0=0.0, ws=3.5, wc=2.0, wsp=1.925, rescale_phi=0.48, gamma=1.0, lscale=1.0)

    regimes = [
        ("t75_s085", ze_075, {k: v for k, v in kw_075.items() if k != "draft_lambda"}),
        ("t00_s150", None, {k: v for k, v in kw_000_s150.items() if k != "draft_lambda"}),
        ("t00_g100_ref", None, kw_000_g100),
    ]
    out = {}
    for reg_name, dz, kw in regimes:
        for q_name, q_tensor in q_variants.items():
            arm = f"{reg_name}__{q_name}"
            zo = _run_pcore_batch(
                pcore, dz, c_ep, c_y16, q_tensor, c_d16, c_tid, raw_bank,
                steps=6, solver="dpm2m", device=device, **kw,
            )
            m = scorer.score_latents(zo, cross_tasks, with_lpips=True)
            out[arm] = {"regime": reg_name, "q32_mode": q_name, **kw, **m}
            print(f"  [Q32] {arm:24s} | C={m['dino_c']:.4f} S={m['dino_s']:.4f} Top5={m['dino_s_top5']:.4f} Top1={m['csd_top1']*100:5.2f}% LP={m['lpips']:.4f}", flush=True)
    return out


@torch.no_grad()
def run_pseudohuber_audit(
    pcore: PCoreSLFUNet,
    dec,
    raw_bank: dict,
    device: str = "cuda",
    delta: float = 0.05,
    n_per_style: int = 100,
) -> dict:
    """Table 3: Audit |r|/delta across t in {0.1..0.95} x 5 styles x {latent_rms, Haar bands, M_edge/M_int}."""
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    z_all = tr["z"]
    sid_all = tr["sid"].long()
    q32_all = c21["train"]["q32"]
    y16_all = coarse_y16_lcn(tr["y_64"].float())
    sub_raw417 = raw_bank["sub_raw417"]

    gen = torch.Generator().manual_seed(SEED_V30 + 303)
    picks = []
    for s in range(5):
        idx_s = (sid_all == s).nonzero(as_tuple=True)[0]
        perm = torch.randperm(len(idx_s), generator=gen)[:n_per_style]
        picks.append(idx_s[perm])
    sel = torch.cat(picks, 0)
    z1_cpu = z_all[sel].float()
    tid_cpu = sid_all[sel]
    q32_cpu = q32_all[sel].float()
    y16_cpu = y16_all[sel].float()

    # Deterministic K=8 submode centroid matching training condition + M_edge/M_int mask downsampled to 64x64
    sub_k = torch.randint(0, 8, (len(sel),), generator=gen)
    u_cpu = sub_raw417[tid_cpu, sub_k].float()
    m_edge_64_list = []
    for st in range(0, len(sel), 32):
        sl = slice(st, min(st + 32, len(sel)))
        rgb = decode_s10(dec, z1_cpu[sl].to(device), batch=32, output_cpu=False).clamp(0.0, 1.0)
        me_512, _ = structure_tensor_edge_mask(rgb)
        m_edge_64_list.append(F.avg_pool2d(me_512, kernel_size=8, stride=8).cpu())
    m_edge_64 = torch.cat(m_edge_64_list, 0)  # (N, 1, 64, 64)
    m_int_64 = 1.0 - m_edge_64

    z0_cpu = torch.randn(z1_cpu.shape, generator=gen)
    target_v_cpu = z1_cpu - z0_cpu

    taus = (0.10, 0.30, 0.50, 0.70, 0.85, 0.95)
    table: dict[str, dict] = {}
    for tau_v in taus:
        t_key = f"t{int(round(tau_v*100)):02d}"
        by_style: dict[str, dict[str, list[float]]] = {s: defaultdict(list) for s in STYLES}
        for st in range(0, len(sel), 32):
            sl = slice(st, min(st + 32, len(sel)))
            z1 = z1_cpu[sl].to(device)
            z0 = z0_cpu[sl].to(device)
            tv = target_v_cpu[sl].to(device)
            zt = (1.0 - tau_v) * z0 + tau_v * z1
            tb = tid_cpu[sl].to(device)
            tau_b = torch.full((len(tb),), float(tau_v), device=device)
            with bf16_autocast(device):
                pv = pcore(zt, y16_cpu[sl].to(device), q32_cpu[sl].to(device), tb, u_cpu[sl].to(device), tau_b).float()
            r = pv - tv
            rms = r.square().mean(dim=(1, 2, 3)).sqrt()
            ll, lh, hl, hh = dwt2_haar(r)
            ll_r = ll.abs().mean(dim=(1, 2, 3))
            hf_r = ((lh.abs() + hl.abs() + hh.abs()) / 3.0).mean(dim=(1, 2, 3))
            me = m_edge_64[sl].to(device)
            mi = m_int_64[sl].to(device)
            ed_r = (r.abs() * me).sum(dim=(1, 2, 3)) / (4.0 * me.sum(dim=(1, 2, 3)).clamp_min(1e-4))
            in_r = (r.abs() * mi).sum(dim=(1, 2, 3)) / (4.0 * mi.sum(dim=(1, 2, 3)).clamp_min(1e-4))

            elem_abs = r.abs().flatten(1)
            sat_gt10 = (elem_abs / delta > 10.0).float().mean(dim=1)
            grad_w = delta / torch.sqrt(rms.square() + delta * delta)

            for i in range(len(tb)):
                sn = STYLES[int(tb[i].item())]
                by_style[sn]["rms_over_delta"].append(float(rms[i].item() / delta))
                by_style[sn]["grad_weight"].append(float(grad_w[i].item()))
                by_style[sn]["frac_elem_gt10"].append(float(sat_gt10[i].item()))
                by_style[sn]["LL_over_delta"].append(float(ll_r[i].item() / delta))
                by_style[sn]["HF_over_delta"].append(float(hf_r[i].item() / delta))
                by_style[sn]["M_edge_over_delta"].append(float(ed_r[i].item() / delta))
                by_style[sn]["M_int_over_delta"].append(float(in_r[i].item() / delta))

        row_t = {}
        for s in STYLES:
            row_t[s] = {k: round(float(np.mean(v)), 4) for k, v in by_style[s].items()}
        all_keys = list(row_t[STYLES[0]].keys())
        row_t["All"] = {k: round(float(np.mean([row_t[s][k] for s in STYLES])), 4) for k in all_keys}
        table[t_key] = row_t
        print(
            f"  [PHuber t={tau_v:.2f}] All | rms/d={row_t['All']['rms_over_delta']:.2f} "
            f"gw={row_t['All']['grad_weight']:.4f} HF/d={row_t['All']['HF_over_delta']:.2f} "
            f"M_edge/d={row_t['All']['M_edge_over_delta']:.2f} (Uki edge={row_t['Ukiyo_e']['M_edge_over_delta']:.2f}, Min int={row_t['Minimalism']['M_int_over_delta']:.2f})",
            flush=True,
        )
    return {"delta": delta, "n_per_style": n_per_style, "by_tau": table}


@torch.no_grad()
def benchmark_cold_e2e_rgb_timing(ecore, pcore, dec, raw_stats, priors, raw_bank, tasks, src_feats, device: str = "cuda") -> dict:
    """Table 4: Real cold RGB->RGB end-to-end timing (SD0 VAE Enc + DINOv2 + Gen + S10B) on 4090."""
    vae = AutoencoderKL.from_pretrained(str(SD0_VAE_DIR), local_files_only=True, torch_dtype=torch.float16).to(device).eval()
    dino = load_dino_model(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()
    sf = float(vae.config.scaling_factor)

    from exp.v29_biglittle.pcore_model import match_raw_k8_submode
    from exp.v29_biglittle.phase2_tune import integrate_pcore_trajectory
    from src.utils.structure import latent_to_structure_64
    from torchvision import transforms
    dino_tf = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    q32_proj = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt").get("proj_32", None)
    if q32_proj is not None:
        q32_proj = q32_proj.to(device).float()
    else:
        q32_proj = torch.linalg.qr(torch.randn(384, 32, generator=torch.Generator().manual_seed(0)))[0].to(device)

    kw_p = {k: v for k, v in default_knob_schedule(0.85, use_gamma=True).items() if k != "draft_lambda"}

    timings = {}
    for bs in (1, 16):
        rgb01 = torch.stack([src_feats["raw_rgb"][tasks[i]["source_stem"]] for i in range(bs)]).to(device).float()
        ti = torch.tensor([tasks[i]["target_style_id"] for i in range(bs)], dtype=torch.long, device=device)
        ep = torch.randn(bs, 4, 64, 64, device=device)

        def _encode_step():
            return vae.encode((rgb01 * 2.0 - 1.0).half()).latent_dist.mean.float() * sf

        def _struct_dino_step(zs):
            gray = rgb01.mean(1, keepdim=True).repeat(1, 3, 1, 1)
            inp_d = dino_tf(F.interpolate(gray, size=(224, 224), mode="bicubic", align_corners=False))
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                hidden = dino(inp_d.half()).last_hidden_state
            patches = hidden[:, 5:] if hidden.shape[1] == 261 else hidden[:, 1:]
            p = F.normalize(patches.float(), dim=-1).transpose(1, 2).reshape(bs, 384, 16, 16)
            pw = (p - p.mean((2, 3), keepdim=True)) / p.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-5)
            d16 = pw / pw.norm(dim=1, keepdim=True).clamp_min(1e-6) * math.sqrt(384.0)
            d16 = d16 - d16.mean((2, 3), keepdim=True)
            q32 = torch.einsum("bchw,ck->bkhw", d16, q32_proj)
            c64 = latent_to_structure_64(zs, w_luma, b_luma)
            y16 = project_latent_y16_lcn(zs, w_luma, b_luma)
            u_st = match_raw_k8_submode(d16, ti, raw_bank)
            return c64, q32, y16, u_st

        # Warmup
        for _ in range(5):
            zs = _encode_step()
            c64, q32, y16, u_st = _struct_dino_step(zs)
            ze = ecore(zs, c64, q32, ti, torch.full((bs,), 0.75, device=device), raw_stats, priors, noise=ep)
            zo = integrate_pcore_trajectory(pcore, ze, ep, y16, q32, ti, u_st, steps=6, solver="dpm2m", **kw_p)
            _ = decode_s10(dec, zo, batch=bs, output_cpu=False)

        n_rep = 20
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            zs = _encode_step()
        torch.cuda.synchronize()
        enc_ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * bs)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            c64, q32, y16, u_st = _struct_dino_step(zs)
        torch.cuda.synchronize()
        dino_ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * bs)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _ = decode_s10(dec, zs, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * bs)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _ = ecore(zs, c64, q32, ti, torch.full((bs,), 0.60, device=device), raw_stats, priors, noise=ep)
        torch.cuda.synchronize()
        ec_ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * bs)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            ze = ecore(zs, c64, q32, ti, torch.full((bs,), 0.75, device=device), raw_stats, priors, noise=ep)
            _ = integrate_pcore_trajectory(pcore, ze, ep, y16, q32, ti, u_st, steps=6, solver="dpm2m", **kw_p)
        torch.cuda.synchronize()
        pc_ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * bs)

        ec_hot = ec_ms + dec_ms
        pc_hot = pc_ms + dec_ms
        ec_cold = enc_ms + dino_ms + ec_ms + dec_ms
        pc_cold = enc_ms + dino_ms + pc_ms + dec_ms
        timings[f"b{bs}"] = {
            "vae_enc_fp16_ms": round(enc_ms, 2),
            "dino_struct_ms": round(dino_ms, 2),
            "ecore_only_ms": round(ec_ms, 2),
            "pcore_with_draft_only_ms": round(pc_ms, 2),
            "s10b_dec_ms": round(dec_ms, 2),
            "ecore_hot_ms": round(ec_hot, 2),
            "ecore_hot_img_s": round(1000.0 / ec_hot, 1),
            "ecore_cold_e2e_ms": round(ec_cold, 2),
            "ecore_cold_e2e_img_s": round(1000.0 / ec_cold, 1),
            "pcore_hot_ms": round(pc_hot, 2),
            "pcore_hot_img_s": round(1000.0 / pc_hot, 1),
            "pcore_cold_e2e_ms": round(pc_cold, 2),
            "pcore_cold_e2e_img_s": round(1000.0 / pc_cold, 1),
        }
        print(f"  [Timing b={bs:2d}] enc={enc_ms:.2f}ms dino={dino_ms:.2f}ms ec={ec_ms:.2f}ms pc={pc_ms:.2f}ms s10={dec_ms:.2f}ms | EC cold={ec_cold:.2f}ms ({1000/ec_cold:.1f} img/s) | PC cold={pc_cold:.2f}ms ({1000/pc_cold:.1f} img/s)", flush=True)

    del vae, dino
    gc.collect()
    torch.cuda.empty_cache()
    return timings


def run_p0_diagnostics(device: str = "cuda") -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V30)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tasks, z_src, _ = tasks_and_sources()
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)

    scorer = FastProbeScorer(device=device)
    t1_p = OUT / "p0_t1.json"
    print("\n=== P0.1: Unified Cross600 Per-Style + Same150 (DINO-C / LPIPS / RGB MAE) ===", flush=True)
    if t1_p.exists():
        table1 = read_json(t1_p)
    else:
        table1 = compute_table1_unified_and_same150(tasks, scorer.src, device=device)
        save_json(t1_p, table1)

    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pc_saved = torch.load(PCORE_CKPT, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=bool(pc_saved.get("use_gamma", False)),
        normalize_u=bool(pc_saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_saved["ema"], strict=True)

    cross_idx = [i for i, t in enumerate(tasks) if t["source_style_id"] != t["target_style_id"]]
    cross_tasks = [tasks[i] for i in cross_idx]
    c_idx = torch.tensor(cross_idx, dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)

    t2_p = OUT / "p0_t2.json"
    print("\n=== P0.2: Q32 6-Arm Causal Ablation on Full Cross600 ===", flush=True)
    if t2_p.exists():
        table2 = read_json(t2_p)
    else:
        table2 = run_q32_six_arms(
            pcore, scorer, cross_tasks,
            z_src[c_idx], eps_750[c_idx], y16_750[c_idx], c21["test750"]["q32"].float()[c_idx],
            ts["dino_16"].float()[c_idx], ts["c_64"].float()[c_idx], tid_750[c_idx],
            raw_bank, ecore, raw_stats, priors, device=device,
        )
        save_json(t2_p, table2)

    # Free Scorer (keep S10 decoder for P0.3 & P0.4)
    dec = scorer.dec
    src_feats = scorer.src
    del scorer.stack, scorer.bank
    gc.collect()
    torch.cuda.empty_cache()

    t3_p = OUT / "p0_t3.json"
    print("\n=== P0.3: Pseudo-Huber |r|/delta Audit (t x style x Haar / M_edge / M_int) ===", flush=True)
    if t3_p.exists():
        table3 = read_json(t3_p)
    else:
        table3 = run_pseudohuber_audit(pcore, dec, raw_bank, device=device)
        save_json(t3_p, table3)

    t4_p = OUT / "p0_t4.json"
    print("\n=== P0.4: Real Cold RGB->RGB End-to-End Timing (SD0 VAE Enc + DINOv2 + Gen + S10B) ===", flush=True)
    if t4_p.exists():
        table4 = read_json(t4_p)
    else:
        table4 = benchmark_cold_e2e_rgb_timing(ecore, pcore, dec, raw_stats, priors, raw_bank, tasks, src_feats, device=device)
        save_json(t4_p, table4)

    report = {
        "updated_utc": utc(),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "pcore_ckpt": str(PCORE_CKPT),
        "ecore_ckpt": str(ECORE_CKPT),
        "table1_unified_and_same150": table1,
        "table2_q32_six_arms": table2,
        "table3_pseudohuber_audit": table3,
        "table4_cold_e2e_timing": table4,
    }
    out_p = OUT / "p0_diagnostics.json"
    save_json(out_p, report)
    print(f"\n[V30 P0 DONE] elapsed={report['elapsed_min']}m -> {out_p}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="V30 Phase P0 Diagnostic Suite")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_p0_diagnostics(device=args.device)


if __name__ == "__main__":
    main()
