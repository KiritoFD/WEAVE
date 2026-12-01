"""Zero-retraining 5-Probe Diagnostic Suite for V29 big.LITTLE mid-range dip (DINO-C in [0.55, 0.68]).

Runs on RTX 4090 (~10-15 min total) using frozen E-Core (Adv1NFE_V22_projgan) & P-Core (PStar_seed0_s3500):
  Probe 1: Draft starting points (E-Core l=0.60/0.75/1.00, zero-model z0_perp, V19_T4) x tau0 in {0.72, 0.78, 0.84}
  Probe 2: Same-style high-tau0 self-reconstruction (tid=sid, ws=1.0, wc=1.0, wsp=0.0, phi=0.0) at tau0 in {0.65, 0.75, 0.85}
  Probe 3: Mid-range CFG small grid on Probe 1 winner: tau0 in {0.75, 0.80} x ws x wc x phi (72 configs)
  Probe 4: Full Cross600 per-task differential V29_Final_seed0_s085 - V20_D2_core_slf_bal (by style & LPIPS/luma/HF buckets)
  Probe 5: Zero-cost 1D P_Y luma pull-back (alpha_Y in {0.2, 0.4, 0.6}) at output & last-2-steps (P_C untouched)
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
from PIL import Image

if not hasattr(np, "_core") and hasattr(np, "core"):
    sys.modules.setdefault("numpy._core", np.core)
    for _sub in ("multiarray", "umath", "numeric", "_multiarray_umath"):
        if hasattr(np.core, _sub):
            sys.modules.setdefault(f"numpy._core.{_sub}", getattr(np.core, _sub))

from exp.v18 import tasks_and_sources
from exp.v19.fiber_duality import apply_latent_chroma_shift
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import (
    ECORE_CKPT,
    OUT,
    SEED_V29,
    STYLES,
    RawWriterV29,
    run_measure_v29,
)
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase2_tune import default_knob_schedule
from src.utils import FeatureStack, decode_s10, load_s10_decoder, reference_bank
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import REPO as ROOT, bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


def select_stratified_cross150(tasks: list[dict], target_n: int = 150) -> list[int]:
    """Deterministically select 150 Cross600 indices balanced across all 20 (src, tgt) style pairs."""
    by_pair: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, t in enumerate(tasks):
        ss, ts = int(t["source_style_id"]), int(t["target_style_id"])
        if ss != ts:
            by_pair[(ss, ts)].append(idx)
    pairs = sorted(by_pair.keys())
    base_k, rem = divmod(target_n, len(pairs))
    picked: list[int] = []
    for p_i, key in enumerate(pairs):
        pool = by_pair[key]
        k = base_k + (1 if p_i < rem else 0)
        step = len(pool) / float(k)
        chosen = [pool[int(round((j + 0.5) * step - 0.5))] for j in range(k)]
        picked.extend(chosen[:k])
    return sorted(picked)


def load_raw_latents_aligned(raw_dir: Path, task_ids: list[str]) -> torch.Tensor:
    """Load z_final from any RawWriter directory aligned exactly to task_ids."""
    meta = read_json(raw_dir / "meta.json")
    want = set(task_ids)
    by_id: dict[str, torch.Tensor] = {}
    for entry in meta["batches"]:
        ids = entry["ids"]
        if not any(tid in want for tid in ids):
            continue
        pl = torch.load(raw_dir / entry["file"], map_location="cpu", weights_only=False)
        zf = pl["z_final"]
        for tid_s, z in zip(pl["ids"], zf):
            if tid_s in want:
                by_id[tid_s] = z.half()
    missing = [tid for tid in task_ids if tid not in by_id]
    if missing:
        raise KeyError(f"{raw_dir} missing {len(missing)} task_ids, first={missing[0]!r}")
    return torch.stack([by_id[tid] for tid in task_ids], dim=0)


def pull_luma_py(z: torch.Tensor, z_src: torch.Tensor, p_y: torch.Tensor, alpha_y: float) -> torch.Tensor:
    """Pull only the 1D luminance projection P_Y(z) toward P_Y(z_src); P_C chrominance/strokes stay untouched."""
    if alpha_y <= 0.0:
        return z
    py = p_y.to(device=z.device, dtype=torch.float32)
    return z.float() + float(alpha_y) * torch.einsum("ij,bjhw->bihw", py, z_src.float() - z.float())


@torch.no_grad()
def integrate_pcore_custom(
    model: PCoreSLFUNet,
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
    rescale_phi: float = 0.433,
    gamma: float = 1.0,
    lscale: float = 0.857,
    steps: int = 6,
    solver: str = "dpm2m",
    z_src: torch.Tensor | None = None,
    p_y: torch.Tensor | None = None,
    last2_alpha_y: float = 0.0,
    unguided_cond_only: bool = False,
) -> torch.Tensor:
    """DPM-2M / RK2 integrator supporting unguided Probe 2 and Probe 5 last-2-step P_Y pull-back."""
    dev = eps.device
    B = len(eps)
    tau_v = torch.zeros(B, device=dev) if (tau0 <= 0.0 or ze is None) else torch.full((B,), float(tau0), device=dev)
    z = eps.clone() if (tau0 <= 0.0 or ze is None) else ((1.0 - tau0) * eps + tau0 * ze)

    f0 = torch.zeros(B, dtype=torch.bool, device=dev)
    f1 = torch.ones(B, dtype=torch.bool, device=dev)
    ls = torch.full((B,), float(lscale), device=dev)
    g_t = torch.full((B,), float(gamma), device=dev) if model.use_gamma else None

    if not unguided_cond_only:
        ls0 = torch.zeros(B, device=dev)
        y4 = y16.repeat(4, 1, 1, 1)
        q4 = q32.repeat(4, 1, 1, 1)
        s4 = tid.repeat(4)
        u4 = u_style.repeat(4, 1)
        ds4 = torch.cat([f0, f0, f1, f1], 0)
        dc4 = torch.cat([f0, f1, f0, f1], 0)
        lsc4 = torch.cat([ls, ls0, ls, ls0], 0)
        g4 = g_t.repeat(4) if g_t is not None else None

    def _vel(zz: torch.Tensor, t_scalar: torch.Tensor, prog: float) -> torch.Tensor:
        if unguided_cond_only:
            with bf16_autocast(str(dev)):
                return model(
                    zz, y16, q32, tid, u_style, t_scalar,
                    drop_style=f0, drop_content=f0, layout_scale=ls, gamma=g_t,
                ).float()
        with bf16_autocast(str(dev)):
            v_sc, v_s0, v_0c, v_00 = model(
                zz.repeat(4, 1, 1, 1), y4, q4, s4, u4, t_scalar.repeat(4),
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
        return vr

    warped = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    prev_v = None
    for i in range(steps):
        p0 = float(warped[i].item())
        p1 = float(warped[i + 1].item())
        dp = p1 - p0
        dt = dp * (1.0 - tau_v).view(B, 1, 1, 1)
        t0 = tau_v + p0 * (1.0 - tau_v)

        if solver == "rk2":
            v1 = _vel(z, t0, p0)
            pm = 0.5 * (p0 + p1)
            v2 = _vel(z + 0.5 * dt * v1, tau_v + pm * (1.0 - tau_v), pm)
            z = z + dt * v2
        elif solver == "dpm2m":
            v1 = _vel(z, t0, p0)
            if prev_v is None:
                pm = 0.5 * (p0 + p1)
                v2 = _vel(z + 0.5 * dt * v1, tau_v + pm * (1.0 - tau_v), pm)
                z = z + dt * v2
            else:
                dp_prev = float(warped[i].item() - warped[i - 1].item())
                r = dp / max(dp_prev, 1e-5)
                z = z + dt * (v1 + 0.5 * r * (v1 - prev_v))
            prev_v = v1
        else:
            raise ValueError(f"Unknown solver: {solver}")

        if last2_alpha_y > 0.0 and z_src is not None and p_y is not None and i >= steps - 2:
            step_a = 1.0 - (1.0 - last2_alpha_y) ** 0.5
            z = pull_luma_py(z, z_src, p_y, step_a)
    return z


class FastProbeScorer:
    """In-memory canonical S10 + FeatureStack scorer (zero disk PNG churn)."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.dec = load_s10_decoder(device)
        self.stack = FeatureStack(device)
        self.bank = reference_bank(device)
        self.proto = self.stack.csd_prototypes  # (5, D) numpy
        self.rd = self.bank["dino"]
        self.rc = self.bank["clip"]
        self.src = torch.load(ROOT / "runs/v6_r2/cache/tasks750_source_features.pt", map_location="cpu", weights_only=False)
        self.ref_m = read_json(ROOT / "eval_protocol/references_v1.json")["references"]
        self.ref_stems = [[r["stem"] for r in self.ref_m[s]] for s in STYLES]

    @torch.no_grad()
    def score_latents(self, z: torch.Tensor, tasks_sub: list[dict], *, with_lpips: bool = False) -> dict:
        u8 = (decode_s10(self.dec, z.to(self.device).float(), batch=32, output_cpu=True).clamp(0.0, 1.0) * 255.0).round().byte()
        imgs = [Image.fromarray(a) for a in u8.permute(0, 2, 3, 1).numpy()]
        fout = self.stack.extract(imgs, batch=32)
        df, cf, clf = fout["dino"], fout["csd"], fout["clip"]

        dino_s_list, top5_list, dino_c_list, clip_s_list, top1_list, margin_list = [], [], [], [], [], []
        top1_by_tgt = defaultdict(list)
        ds_by_tgt = defaultdict(list)
        dc_by_tgt = defaultdict(list)

        scores_mat = []
        for s_id, p in enumerate(self.rd):
            sim = (df @ p.T).clone()
            stems = self.ref_stems[s_id]
            for i, t in enumerate(tasks_sub):
                if t["source_stem"] in stems:
                    sim[i, stems.index(t["source_stem"])] = -1e9
            scores_mat.append(sim)

        raw_dino = self.src["raw_dino"]
        df_np = df.cpu().numpy()
        clips = (clf @ self.rc.T).cpu().numpy()
        cs = cf @ self.proto.T

        for i, t in enumerate(tasks_sub):
            ts = int(t["target_style_id"])
            sim_row = scores_mat[ts][i]
            ds = float(sim_row.max().item())
            t5 = float(sim_row.topk(5).values.mean().item())
            dc = float(df_np[i] @ raw_dino[t["source_stem"]])
            cls_s = float(clips[i, ts])
            pred = int(cs[i].argmax())
            t1 = int(pred == ts)
            marg = float(cs[i, ts] - np.delete(cs[i], ts).max())
            dino_s_list.append(ds)
            top5_list.append(t5)
            dino_c_list.append(dc)
            clip_s_list.append(cls_s)
            top1_list.append(t1)
            margin_list.append(marg)
            top1_by_tgt[STYLES[ts]].append(t1)
            ds_by_tgt[STYLES[ts]].append(ds)
            dc_by_tgt[STYLES[ts]].append(dc)

        res = {
            "n": len(tasks_sub),
            "dino_c": round(float(np.mean(dino_c_list)), 4),
            "dino_s": round(float(np.mean(dino_s_list)), 4),
            "dino_s_top5": round(float(np.mean(top5_list)), 4),
            "clip_s": round(float(np.mean(clip_s_list)), 4),
            "csd_top1": round(float(np.mean(top1_list)), 4),
            "csd_margin": round(float(np.mean(margin_list)), 4),
            "per_tgt_top1": {s: round(float(np.mean(top1_by_tgt[s])), 4) for s in STYLES if top1_by_tgt[s]},
            "per_tgt_dino_s": {s: round(float(np.mean(ds_by_tgt[s])), 4) for s in STYLES if ds_by_tgt[s]},
            "per_tgt_dino_c": {s: round(float(np.mean(dc_by_tgt[s])), 4) for s in STYLES if dc_by_tgt[s]},
        }
        if with_lpips:
            raw_rgb = torch.stack([self.src["raw_rgb"][t["source_stem"]] for t in tasks_sub])
            lp = self.stack.lpips_vs(u8, raw_rgb, batch=16).cpu().numpy()
            res["lpips"] = round(float(np.mean(lp)), 4)
        return res


def _run_pcore_batch(
    pcore: PCoreSLFUNet,
    draft_cpu: torch.Tensor | None,
    eps_cpu: torch.Tensor,
    y16_cpu: torch.Tensor,
    q32_cpu: torch.Tensor,
    d16_cpu: torch.Tensor,
    tid_cpu: torch.Tensor,
    raw_bank: dict,
    *,
    tau0: float,
    ws: float,
    wc: float,
    wsp: float,
    rescale_phi: float,
    gamma: float = 1.0,
    lscale: float = 0.857,
    steps: int = 6,
    solver: str = "dpm2m",
    z_src_cpu: torch.Tensor | None = None,
    p_y: torch.Tensor | None = None,
    last2_alpha_y: float = 0.0,
    unguided_cond_only: bool = False,
    device: str = "cuda",
) -> torch.Tensor:
    outs = []
    bs = 32
    for st in range(0, len(tid_cpu), bs):
        sl = slice(st, min(st + bs, len(tid_cpu)))
        ti = tid_cpu[sl].to(device)
        u_st = match_raw_k8_submode(d16_cpu[sl].to(device).float(), ti, raw_bank)
        ze = draft_cpu[sl].to(device).float() if (draft_cpu is not None and tau0 > 0.0) else None
        zs = z_src_cpu[sl].to(device).float() if z_src_cpu is not None else None
        zo = integrate_pcore_custom(
            pcore, ze, eps_cpu[sl].to(device).float(),
            y16_cpu[sl].to(device).float(), q32_cpu[sl].to(device).float(), ti, u_st,
            tau0=tau0, ws=ws, wc=wc, wsp=wsp, rescale_phi=rescale_phi, gamma=gamma, lscale=lscale,
            steps=steps, solver=solver, z_src=zs, p_y=p_y, last2_alpha_y=last2_alpha_y,
            unguided_cond_only=unguided_cond_only,
        )
        outs.append(zo.cpu().half())
    return torch.cat(outs, dim=0)


def _laplacian_hf_energy(y_bchw: torch.Tensor) -> torch.Tensor:
    """Normalized high-frequency Laplacian energy per image on [0, 1] luminance tensor."""
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=y_bchw.device, dtype=torch.float32).view(1, 1, 3, 3)
    lap = F.conv2d(y_bchw, k, padding=1)
    return lap.square().mean(dim=(1, 2, 3))


def run_probe4_cross600_diff(tasks: list[dict], src_feats: dict, device: str = "cuda") -> dict:
    """Probe 4: Per-task V29_Final_seed0_s085 - V20_D2_core_slf_bal on all Cross600 tasks."""
    t0 = time.monotonic()
    r85 = {r["task_id"]: r for r in read_json(OUT / "measured/V29_Final_seed0_s085/eval.json")["rows"] if r["is_cross"]}
    rd2 = {r["task_id"]: r for r in read_json(ROOT / "runs/v20/measured/V20_D2_core_slf_bal/eval.json")["rows"] if r["is_cross"]}

    cross_ids = [t["task_id"] for t in tasks if t["source_style_id"] != t["target_style_id"]]
    # Load RGBs directly from raw meta for all 600 cross tasks to compute luma correlation and HF energy ratio
    def _load_rgb_u8(raw_dir: Path) -> dict[str, torch.Tensor]:
        meta = read_json(raw_dir / "meta.json")
        want = set(cross_ids)
        out = {}
        for entry in meta["batches"]:
            if not any(tid in want for tid in entry["ids"]):
                continue
            pl = torch.load(raw_dir / entry["file"], map_location="cpu", weights_only=False)
            for tid_s, im in zip(pl["ids"], pl["rgb_u8"]):
                if tid_s in want:
                    out[tid_s] = im
        return out

    u8_85 = _load_rgb_u8(OUT / "raw/V29_Final_seed0_s085")
    u8_d2 = _load_rgb_u8(ROOT / "runs/v20/raw/V20_D2_core_slf_bal")
    w_rec601 = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)

    rows = []
    for st in range(0, len(cross_ids), 64):
        sl = cross_ids[st:st + 64]
        g85 = torch.stack([u8_85[tid] for tid in sl]).to(device).float() / 255.0
        gd2 = torch.stack([u8_d2[tid] for tid in sl]).to(device).float() / 255.0
        gsr = torch.stack([src_feats["raw_rgb"][r85[tid]["src_stem"]] for tid in sl]).to(device).float()
        y85 = (g85 * w_rec601).sum(1, keepdim=True)
        yd2 = (gd2 * w_rec601).sum(1, keepdim=True)
        ysr = (gsr * w_rec601).sum(1, keepdim=True)

        hf85 = (_laplacian_hf_energy(y85) / _laplacian_hf_energy(ysr).clamp_min(1e-7)).sqrt().cpu().numpy()
        hfd2 = (_laplacian_hf_energy(yd2) / _laplacian_hf_energy(ysr).clamp_min(1e-7)).sqrt().cpu().numpy()

        def _corr(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
            a0 = a.flatten(1) - a.flatten(1).mean(1, keepdim=True)
            b0 = b.flatten(1) - b.flatten(1).mean(1, keepdim=True)
            return ((a0 * b0).mean(1) / (a0.std(1).clamp_min(1e-6) * b0.std(1).clamp_min(1e-6))).cpu().numpy()

        lc85 = _corr(y85, ysr)
        lcd2 = _corr(yd2, ysr)
        for i, tid_s in enumerate(sl):
            a, b = r85[tid_s], rd2[tid_s]
            rows.append({
                "task_id": tid_s,
                "src_style": a["src_style"],
                "tgt_style": a["tgt_style"],
                "dC": float(a["dino_c"] - b["dino_c"]),
                "dS": float(a["dino_s"] - b["dino_s"]),
                "dTop1": int(a["target_top1"]) - int(b["target_top1"]),
                "dLPIPS": float(a["lpips"] - b["lpips"]),
                "lpips_85": float(a["lpips"]),
                "lpips_d2": float(b["lpips"]),
                "luma_corr_85": float(lc85[i]),
                "luma_corr_d2": float(lcd2[i]),
                "hf_ratio_85": float(hf85[i]),
                "hf_ratio_d2": float(hfd2[i]),
            })

    def _agg(sub: list[dict]) -> dict:
        return {
            "n": len(sub),
            "dC": round(float(np.mean([r["dC"] for r in sub])), 4),
            "dS": round(float(np.mean([r["dS"] for r in sub])), 4),
            "dTop1_pp": round(float(np.mean([r["dTop1"] for r in sub])) * 100.0, 2),
            "dLPIPS": round(float(np.mean([r["dLPIPS"] for r in sub])), 4),
            "luma_corr_85": round(float(np.mean([r["luma_corr_85"] for r in sub])), 4),
            "luma_corr_d2": round(float(np.mean([r["luma_corr_d2"] for r in sub])), 4),
            "hf_ratio_85": round(float(np.mean([r["hf_ratio_85"] for r in sub])), 4),
            "hf_ratio_d2": round(float(np.mean([r["hf_ratio_d2"] for r in sub])), 4),
        }

    def _tertiles(key: str) -> dict:
        vals = np.array([r[key] for r in rows])
        q33, q67 = float(np.quantile(vals, 1 / 3)), float(np.quantile(vals, 2 / 3))
        return {
            f"low_le_{q33:.3f}": _agg([r for r in rows if r[key] <= q33]),
            f"mid_{q33:.3f}_{q67:.3f}": _agg([r for r in rows if q33 < r[key] <= q67]),
            f"high_gt_{q67:.3f}": _agg([r for r in rows if r[key] > q67]),
        }

    return {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "overall": _agg(rows),
        "per_tgt_style": {s: _agg([r for r in rows if r["tgt_style"] == s]) for s in STYLES},
        "per_src_style": {s: _agg([r for r in rows if r["src_style"] == s]) for s in STYLES},
        "buckets_lpips_85": _tertiles("lpips_85"),
        "buckets_luma_corr_85": _tertiles("luma_corr_85"),
        "buckets_hf_ratio_85": _tertiles("hf_ratio_85"),
    }


def run_all_probes(device: str = "cuda", *, verify_full750: bool = True) -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V29 + 900)
    t_start = time.monotonic()

    tasks, z_src, _ = tasks_and_sources()
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)

    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    sid_750 = torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    c64_750 = ts["c_64"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    cross150_idx = select_stratified_cross150(tasks, 150)
    same150_idx = [i for i, t in enumerate(tasks) if t["source_style_id"] == t["target_style_id"]]
    cross150_t = [tasks[i] for i in cross150_idx]
    same150_t = [tasks[i] for i in same150_idx]
    c_idx_t = torch.tensor(cross150_idx, dtype=torch.long)
    s_idx_t = torch.tensor(same150_idx, dtype=torch.long)

    # Load frozen E-Core & PStar_seed0
    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pcore_ckpt = OUT / "pcore/PStar_seed0/PStar_seed0_s3500.pt"
    pc_saved = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    use_gamma = bool(pc_saved.get("use_gamma", False))
    pcore = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=use_gamma, normalize_u=bool(pc_saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_saved["ema"], strict=True)

    scorer = FastProbeScorer(device=device)

    # Probe 4 first (~5s, reads V29_s085 & V20_D2 saved full Cross600)
    print("\n=== Running Probe 4: Per-Task Cross600 Diff (V29_s085 - V20_D2) ===", flush=True)
    probe4 = run_probe4_cross600_diff(tasks, scorer.src, device=device)
    print(f"[Probe 4] Overall: {probe4['overall']}", flush=True)
    for st_name, vals in probe4["per_tgt_style"].items():
        print(f"  tgt={st_name:18s} | dC={vals['dC']:+.4f} dS={vals['dS']:+.4f} dTop1={vals['dTop1_pp']:+5.2f}pp lc85={vals['luma_corr_85']:.3f} vs lcD2={vals['luma_corr_d2']:.3f} hf85={vals['hf_ratio_85']:.3f} vs hfD2={vals['hf_ratio_d2']:.3f}", flush=True)

    # Precompute the 5 draft starts on Cross150 + score baselines
    print("\n=== Preparing Probe 1 Draft Starts on Stratified Cross150 ===", flush=True)
    c_zs = z_src[c_idx_t]
    c_ep = eps_750[c_idx_t]
    c_y16 = y16_750[c_idx_t]
    c_q32 = q32_750[c_idx_t]
    c_d16 = d16_750[c_idx_t]
    c_c64 = c64_750[c_idx_t]
    c_tid = tid_750[c_idx_t]

    drafts: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for lam, name in ((0.60, "ecore_l060"), (0.75, "ecore_l075"), (1.00, "ecore_l100")):
            chunks = []
            for st in range(0, len(c_idx_t), 32):
                sl = slice(st, min(st + 32, len(c_idx_t)))
                zo = ecore(c_zs[sl].to(device).float(), c_c64[sl].to(device).float(), c_q32[sl].to(device).float(),
                           c_tid[sl].to(device), torch.full((sl.stop - sl.start,), lam, device=device),
                           raw_stats, priors, noise=c_ep[sl].to(device).float())
                chunks.append(zo.cpu().half())
            drafts[name] = torch.cat(chunks, 0)

        zp_chunks = []
        for st in range(0, len(c_idx_t), 32):
            sl = slice(st, min(st + 32, len(c_idx_t)))
            zp_chunks.append(apply_latent_chroma_shift(c_zs[sl].to(device).float(), c_tid[sl].to(device), priors, alpha=1.0).cpu().half())
        drafts["z0_perp"] = torch.cat(zp_chunks, 0)
        drafts["t4_anchor"] = load_raw_latents_aligned(ROOT / "runs/v19/raw/V19_T4_sweet_vgg_nosid", [t["task_id"] for t in cross150_t])

    # Subset baselines (V20_D2 & current V29_s085 & pure drafts)
    z_d2_c150 = load_raw_latents_aligned(ROOT / "runs/v20/raw/V20_D2_core_slf_bal", [t["task_id"] for t in cross150_t])
    z_85_c150 = load_raw_latents_aligned(OUT / "raw/V29_Final_seed0_s085", [t["task_id"] for t in cross150_t])
    baselines_c150 = {
        "V20_D2": scorer.score_latents(z_d2_c150, cross150_t, with_lpips=True),
        "V29_s085_cur": scorer.score_latents(z_85_c150, cross150_t, with_lpips=True),
        "draft_only": {dname: scorer.score_latents(dz, cross150_t) for dname, dz in drafts.items()},
    }
    print(f"[Baselines Cross150] V20_D2: C={baselines_c150['V20_D2']['dino_c']:.4f} S={baselines_c150['V20_D2']['dino_s']:.4f} Top5={baselines_c150['V20_D2']['dino_s_top5']:.4f} Top1={baselines_c150['V20_D2']['csd_top1']*100:.2f}%", flush=True)
    print(f"[Baselines Cross150] V29_85: C={baselines_c150['V29_s085_cur']['dino_c']:.4f} S={baselines_c150['V29_s085_cur']['dino_s']:.4f} Top5={baselines_c150['V29_s085_cur']['dino_s_top5']:.4f} Top1={baselines_c150['V29_s085_cur']['csd_top1']*100:.2f}%", flush=True)
    for dname, dm in baselines_c150["draft_only"].items():
        print(f"  [Draft only] {dname:11s} | C={dm['dino_c']:.4f} S={dm['dino_s']:.4f} Top5={dm['dino_s_top5']:.4f} Top1={dm['csd_top1']*100:5.2f}%", flush=True)

    # Probe 1: 5 drafts x tau0 in {0.72, 0.78, 0.84} with s=0.85 baseline CFG
    s085_kw = default_knob_schedule(0.85, use_gamma=use_gamma)
    probe1 = {}
    print("\n=== Running Probe 1: Draft Start x tau0 in {0.72, 0.78, 0.84} ===", flush=True)
    for dname, dz in drafts.items():
        for tau0 in (0.72, 0.78, 0.84):
            key = f"{dname}_t{int(round(tau0*100))}"
            zo = _run_pcore_batch(
                pcore, dz, c_ep, c_y16, c_q32, c_d16, c_tid, raw_bank,
                tau0=tau0, ws=s085_kw["ws"], wc=s085_kw["wc"], wsp=s085_kw["wsp"],
                rescale_phi=s085_kw["rescale_phi"], gamma=s085_kw["gamma"], lscale=s085_kw["lscale"],
                steps=6, solver="dpm2m", device=device,
            )
            m = scorer.score_latents(zo, cross150_t)
            probe1[key] = {"draft": dname, "tau0": tau0, **m}
            print(f"  [P1] {key:18s} | C={m['dino_c']:.4f} S={m['dino_s']:.4f} Top5={m['dino_s_top5']:.4f} Top1={m['csd_top1']*100:5.2f}%", flush=True)

    # Probe 2: Same-style high-tau0 self-reconstruction (Same150, ws=1.0, wc=1.0, wsp=0, phi=0)
    print("\n=== Running Probe 2: Same-Style Self-Reconstruction (Same150, tid=sid, unguided ws=wc=1) ===", flush=True)
    s_zs = z_src[s_idx_t]
    s_ep = eps_750[s_idx_t]
    s_y16 = y16_750[s_idx_t]
    s_q32 = q32_750[s_idx_t]
    s_d16 = d16_750[s_idx_t]
    s_sid = sid_750[s_idx_t]
    probe2 = {}
    for tau0 in (0.65, 0.75, 0.85):
        zo = _run_pcore_batch(
            pcore, s_zs, s_ep, s_y16, s_q32, s_d16, s_sid, raw_bank,
            tau0=tau0, ws=1.0, wc=1.0, wsp=0.0, rescale_phi=0.0, gamma=1.0, lscale=1.0,
            steps=6, solver="dpm2m", unguided_cond_only=True, device=device,
        )
        m = scorer.score_latents(zo, same150_t, with_lpips=True)
        m["latent_l1_vs_src"] = round(float((zo.float() - s_zs.float()).abs().mean().item()), 4)
        probe2[f"same_t{int(round(tau0*100))}"] = {"tau0": tau0, **m}
        print(f"  [P2] tau0={tau0:.2f} | C={m['dino_c']:.4f} S={m['dino_s']:.4f} Top1={m['csd_top1']*100:5.2f}% LPIPS={m['lpips']:.4f} zL1={m['latent_l1_vs_src']:.4f} | per_tgt_C={m['per_tgt_dino_c']}", flush=True)

    # Pick Probe 1 winning E-Core/analytical draft (highest DINO-S with DINO-C >= 0.595)
    p1_deployable = [v for v in probe1.values() if v["draft"] != "t4_anchor" and v["dino_c"] >= 0.595]
    if not p1_deployable:
        p1_deployable = [v for v in probe1.values() if v["draft"] != "t4_anchor"]
    p1_winner = max(p1_deployable, key=lambda r: (r["dino_s"], r["dino_c"]))
    win_draft_name = p1_winner["draft"]
    win_draft_z = drafts[win_draft_name]
    print(f"\n=== Probe 3: Mid-Range CFG Grid on Probe 1 Winner ({win_draft_name}) ===", flush=True)

    probe3 = {}
    for tau0 in (0.75, 0.80):
        for ws in (1.2, 1.8, 2.5, 3.5):
            wsp = round(0.55 * ws, 3)
            for wc in (1.0, 2.0, 3.0):
                for phi in (0.0, 0.5, 0.7):
                    key = f"t{int(round(tau0*100))}_ws{ws}_wc{wc}_phi{int(round(phi*10))}"
                    zo = _run_pcore_batch(
                        pcore, win_draft_z, c_ep, c_y16, c_q32, c_d16, c_tid, raw_bank,
                        tau0=tau0, ws=ws, wc=wc, wsp=wsp, rescale_phi=phi, gamma=1.0, lscale=0.92,
                        steps=6, solver="dpm2m", device=device,
                    )
                    m = scorer.score_latents(zo, cross150_t)
                    probe3[key] = {"draft": win_draft_name, "tau0": tau0, "ws": ws, "wc": wc, "wsp": wsp, "phi": phi, **m}
    p3_sorted = sorted(probe3.values(), key=lambda r: (r["dino_c"] >= 0.605, r["dino_s"] + 0.35 * r["dino_c"]), reverse=True)
    print("  Top 10 Probe 3 configs (prioritizing DINO-C >= 0.605, then DINO-S + 0.35*DINO-C):", flush=True)
    for r in p3_sorted[:10]:
        print(f"    t={r['tau0']:.2f} ws={r['ws']:.1f} wc={r['wc']:.1f} phi={r['phi']:.1f} | C={r['dino_c']:.4f} S={r['dino_s']:.4f} Top5={r['dino_s_top5']:.4f} Top1={r['csd_top1']*100:5.2f}%", flush=True)

    # Probe 5: Zero-cost 1D P_Y luma pull-back (alpha_Y in {0.2, 0.4, 0.6})
    print("\n=== Running Probe 5: 1D P_Y Luma Pull-Back (P_C untouched) ===", flush=True)
    p_y = priors["P_Y"]
    best_p3 = p3_sorted[0]
    probe5 = {"posthoc_s085": {}, "posthoc_p3best": {}, "last2_p3best": {}}
    # 5a) Post-hoc on existing V29_s085
    for ay in (0.2, 0.4, 0.6):
        z_py = pull_luma_py(z_85_c150, c_zs, p_y, ay)
        m = scorer.score_latents(z_py, cross150_t, with_lpips=True)
        probe5["posthoc_s085"][f"a{int(round(ay*10))}"] = {"alpha_y": ay, **m}
        print(f"  [P5 posthoc s085] alpha_Y={ay:.1f} | C={m['dino_c']:.4f} S={m['dino_s']:.4f} Top5={m['dino_s_top5']:.4f} Top1={m['csd_top1']*100:5.2f}% LPIPS={m['lpips']:.4f}", flush=True)

    # 5b & 5c) Post-hoc and Last-2-step P_Y pull on Probe 3 winner
    zo_p3 = _run_pcore_batch(
        pcore, win_draft_z, c_ep, c_y16, c_q32, c_d16, c_tid, raw_bank,
        tau0=best_p3["tau0"], ws=best_p3["ws"], wc=best_p3["wc"], wsp=best_p3["wsp"],
        rescale_phi=best_p3["phi"], gamma=1.0, lscale=0.92, steps=6, solver="dpm2m", device=device,
    )
    for ay in (0.2, 0.4, 0.6):
        m_post = scorer.score_latents(pull_luma_py(zo_p3, c_zs, p_y, ay), cross150_t, with_lpips=True)
        probe5["posthoc_p3best"][f"a{int(round(ay*10))}"] = {"alpha_y": ay, **m_post}
        z_last2 = _run_pcore_batch(
            pcore, win_draft_z, c_ep, c_y16, c_q32, c_d16, c_tid, raw_bank,
            tau0=best_p3["tau0"], ws=best_p3["ws"], wc=best_p3["wc"], wsp=best_p3["wsp"],
            rescale_phi=best_p3["phi"], gamma=1.0, lscale=0.92, steps=6, solver="dpm2m",
            z_src_cpu=c_zs, p_y=p_y, last2_alpha_y=ay, device=device,
        )
        m_last2 = scorer.score_latents(z_last2, cross150_t, with_lpips=True)
        probe5["last2_p3best"][f"a{int(round(ay*10))}"] = {"alpha_y": ay, **m_last2}
        print(f"  [P5 p3best] aY={ay:.1f} | post: C={m_post['dino_c']:.4f} S={m_post['dino_s']:.4f} Top1={m_post['csd_top1']*100:5.2f}% LP={m_post['lpips']:.4f} | last2: C={m_last2['dino_c']:.4f} S={m_last2['dino_s']:.4f} Top1={m_last2['csd_top1']*100:5.2f}% LP={m_last2['lpips']:.4f}", flush=True)

    # Free Scorer before optional full-750 canonical subprocess measurement of the winner
    full750_verify = {}
    if verify_full750:
        # Verify Probe 3 winner (no P_Y pull) AND best P5 candidate on FULL 750 protocol cleanly via RawWriterV29
        win_lam = {"ecore_l060": 0.60, "ecore_l075": 0.75, "ecore_l100": 1.00}.get(win_draft_name, 0.75)
        best_p5_post = max(probe5["posthoc_p3best"].values(), key=lambda r: (r["dino_c"] >= 0.610, r["dino_s"]))
        cands = [
            ("Pdbg_full_p3win", win_draft_name, best_p3["tau0"], best_p3["ws"], best_p3["wc"], best_p3["wsp"], best_p3["phi"], 0.0),
            ("Pdbg_full_p3win_py", win_draft_name, best_p3["tau0"], best_p3["ws"], best_p3["wc"], best_p3["wsp"], best_p3["phi"], best_p5_post["alpha_y"]),
        ]
        del scorer.stack, scorer.bank
        gc.collect()
        torch.cuda.empty_cache()

        for arm_tag, d_name, tau0, ws, wc, wsp, phi, ay in cands:
            if (OUT / "measured" / arm_tag / "summary_v29.json").exists():
                full750_verify[arm_tag] = run_measure_v29(arm_tag, device=device)
                continue
            with torch.no_grad():
                if d_name == "z0_perp":
                    dz_full = apply_latent_chroma_shift(z_src.to(device).float(), tid_750.to(device), priors, alpha=1.0).cpu().half()
                else:
                    d_chunks = []
                    for st in range(0, len(tasks), 32):
                        sl = slice(st, min(st + 32, len(tasks)))
                        d_chunks.append(ecore(
                            z_src[sl].to(device).float(), c64_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                            tid_750[sl].to(device), torch.full((sl.stop - sl.start,), win_lam, device=device),
                            raw_stats, priors, noise=eps_750[sl].to(device).float(),
                        ).cpu().half())
                    dz_full = torch.cat(d_chunks, 0)
            zo_full = _run_pcore_batch(
                pcore, dz_full, eps_750, y16_750, q32_750, d16_750, tid_750, raw_bank,
                tau0=tau0, ws=ws, wc=wc, wsp=wsp, rescale_phi=phi, gamma=1.0, lscale=0.92,
                steps=6, solver="dpm2m", device=device,
            )
            if ay > 0.0:
                zo_full = pull_luma_py(zo_full, z_src, p_y, ay).cpu().half()
            writer = RawWriterV29(arm_tag, dec=scorer.dec, device=device)
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                writer.write_batch(zo_full[sl].to(device).float(), tasks[sl])
            writer.finalize(arm=arm_tag, draft=d_name, tau0=tau0, ws=ws, wc=wc, wsp=wsp, phi=phi, alpha_y=ay)
            del dz_full, zo_full
            gc.collect()
            torch.cuda.empty_cache()
            # Run official subprocess evaluator
            full750_verify[arm_tag] = run_measure_v29(arm_tag, device=device)

    report = {
        "updated_utc": utc(),
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
        "pcore_ckpt": str(pcore_ckpt),
        "cross150_indices": cross150_idx,
        "baselines_cross150": baselines_c150,
        "probe1": probe1,
        "probe1_winner": p1_winner,
        "probe2": probe2,
        "probe3": probe3,
        "probe3_top10": p3_sorted[:10],
        "probe4": probe4,
        "probe5": probe5,
        "full750_verify": full750_verify,
    }
    out_p = OUT / "debug_midrange_probes.json"
    save_json(out_p, report)
    print(f"\n[ALL 5 PROBES DONE] elapsed={report['elapsed_min']} min -> {out_p}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V29 big.LITTLE 5 Mid-Range Debug Probes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-full750", action="store_true")
    args = ap.parse_args()
    run_all_probes(device=args.device, verify_full750=not args.no_full750)


if __name__ == "__main__":
    main()
