"""Phase 0 (0.0–1.0h): Zero-training E-Core -> Old Flow scouting + V22/ICME forensics + K=8 raw bank build."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import SLFUNet, coarse_y16_lcn, project_latent_y16_lcn
from exp.v20.submode_patchswd import _kmeans_unit, match_scene_submode
from exp.v22.core import CFGConfig, D5_SOLVER, GateConfig, make_initial_state, predict_guided_velocity, rk2_integrate
from exp.v27.icme_step3_q32_vs_dino16 import make_bottleneck_net
from exp.v27_mainline.dir1_reflow import _integrate_q32_seg
from exp.v27_single.bare_q32 import load_cache
from exp.v27_single.train_prism1plus import haar_signature
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import (
    ECORE_CKPT,
    OUT,
    PEAK1500_CKPT,
    POOL_C_PATH,
    Q32_FLAGSHIP_CKPT,
    ROOT,
    SEED_V29,
    RawWriterV29,
    assert_vram_budget,
    atomic_save,
    run_measure_v29,
)
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


@torch.no_grad()
def build_or_load_ecore_zE_750(device: str = "cuda") -> dict:
    """Compute and cache z_E = E-Core(z_s, lambda=1.0) on test750 + verify lambda=0 identity & latency."""
    cache_p = OUT / "cache/ecore_zE_750.pt"
    if cache_p.exists():
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    tasks, z_src, _ = tasks_and_sources()
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in saved["priors"].items()}

    ecore = build_student_model(saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval()
    ecore.load_state_dict(saved["ema"], strict=True)
    n_params = sum(p.numel() for p in ecore.parameters())

    tid = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    eps_fixed = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))
    q750 = c21["test750"]["q32"]

    z_e_list = []
    max_id_err = 0.0
    for st in range(0, len(tasks), 32):
        sl = slice(st, min(st + 32, len(tasks)))
        zs = z_src[sl].to(device).float()
        c64 = ts["c_64"][sl].to(device).float()
        q32 = q750[sl].to(device).float()
        tb = tid[sl].to(device)
        ep = eps_fixed[sl].to(device).float()
        z0 = ecore(zs, c64, q32, tb, torch.zeros(len(zs), device=device), raw_stats, priors, noise=ep)
        max_id_err = max(max_id_err, float((z0 - zs).abs().max().item()))
        ze = ecore(zs, c64, q32, tb, torch.ones(len(zs), device=device), raw_stats, priors, noise=ep)
        z_e_list.append(ze.cpu().half())
    if max_id_err > 0.0:
        raise RuntimeError(f"E-Core lambda=0 identity violation: {max_id_err}")

    dec = load_s10_decoder(device)
    lat = {}
    for bs in (1, 16):
        zs = z_src[:bs].to(device).float()
        c64 = ts["c_64"][:bs].to(device).float()
        q32 = q750[:bs].to(device).float()
        tb = tid[:bs].to(device)
        st_1 = torch.ones(bs, device=device)
        ep = eps_fixed[:bs].to(device).float()
        for _ in range(8):
            zo = ecore(zs, c64, q32, tb, st_1, raw_stats, priors, noise=ep)
            _ = decode_s10(dec, zo, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            zo = ecore(zs, c64, q32, tb, st_1, raw_stats, priors, noise=ep)
        torch.cuda.synchronize()
        m_ms = (time.perf_counter() - t0) * 1000.0 / (30 * bs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(30):
            zo = ecore(zs, c64, q32, tb, st_1, raw_stats, priors, noise=ep)
            _ = decode_s10(dec, zo, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        e_ms = (time.perf_counter() - t1) * 1000.0 / (30 * bs)
        lat[f"b{bs}"] = {
            "model_ms": round(m_ms, 2),
            "e2e_s10_ms": round(e_ms, 2),
            "img_per_s": round(1000.0 / e_ms, 1),
        }

    del ecore, dec
    gc.collect()
    torch.cuda.empty_cache()

    pl = {
        "z_E": torch.cat(z_e_list, 0),
        "ecore_params": n_params,
        "lambda_zero_max_abs": max_id_err,
        "latency_4090": lat,
    }
    atomic_save(pl, cache_p)
    print(f"[Phase0 E-Core] params={n_params:,} id_err={max_id_err} lat={lat}", flush=True)
    return pl


@torch.no_grad()
def build_or_load_raw_k8_bank(device: str = "cuda") -> dict:
    """Build uncompressed K=8 scene-matched sub-school bank (Oklab 27 + Haar 6 + RGB-DINO mean 384 = 417D, zero StyleFiberEncoder)."""
    bank_p = OUT / "cache/k8_raw417_bank.pt"
    if bank_p.exists():
        return torch.load(bank_p, map_location="cpu", weights_only=False)

    t0 = time.monotonic()
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    tr = v18["train"]
    fnd = load_cache("runs/v19/cache/v19_foundation.pt")
    old_bank = load_cache("runs/v20/cache/core_knn_bank.pt")
    dec = load_s10_decoder(device).to(torch.bfloat16).eval().requires_grad_(False)

    tr_fib = fnd["tr_fib"].float()  # (4400, 795): [:27]=Oklab, [27:411]=RGB DINO mean, [411:]=RGB DINO std
    haar_list = []
    for st in range(0, len(tr["z"]), 32):
        sl = slice(st, min(st + 32, len(tr["z"])))
        rgb = decode_s10(dec, tr["z"][sl].to(device).float(), dtype=torch.bfloat16, batch=sl.stop - sl.start, output_cpu=False)
        haar_list.append(haar_signature(rgb).cpu().float())
    haar_all = torch.cat(haar_list, 0)  # (4400, 6)
    del dec
    torch.cuda.empty_cache()

    raw_417 = torch.cat([tr_fib[:, :27], haar_all, tr_fib[:, 27:411]], dim=1)  # (4400, 417)
    raw_mean = raw_417.mean(dim=0, keepdim=True)
    raw_std = raw_417.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-2)
    norm_417 = (raw_417 - raw_mean) / raw_std

    # Cluster Core-80% (or style core indices) into K=8 sub-schools per style directly in raw 417D space
    d16_tr = tr["dino_16"].float()
    scene_desc = F.normalize(F.avg_pool2d(d16_tr, 4).flatten(1), dim=-1)  # (4400, 6144)
    core_idx_per_style = [ci.cpu().long() for ci in old_bank["core_idx_per_style"]]
    k_sub = 8

    sub_raw417 = torch.zeros(5, k_sub, 417, dtype=torch.float32)
    sub_scene = torch.zeros(5, k_sub, scene_desc.shape[1], dtype=torch.float16)
    sub_exemplar_z = torch.zeros(5, k_sub, 4, 64, 64, dtype=torch.float16)

    for s in range(5):
        ci = core_idx_per_style[s]
        x_s = F.normalize(norm_417[ci], dim=-1)
        _, labels = _kmeans_unit(x_s, k=k_sub, iters=35, seed=SEED_V29 + s)
        for k in range(k_sub):
            m = labels == k
            if not bool(m.any()):
                m = torch.ones(len(ci), dtype=torch.bool)
            grp = ci[m]
            # Uncompressed sub-school raw 417D centroid (normalized by global raw417 mean/std)
            sub_raw417[s, k] = norm_417[grp].mean(dim=0)
            sub_scene[s, k] = F.normalize(scene_desc[grp].mean(dim=0), dim=-1).half()
            # Closest real painting exemplar within sub-school
            sim = F.normalize(norm_417[grp], dim=-1) @ F.normalize(sub_raw417[s, k], dim=-1)
            ex_idx = grp[int(sim.argmax().item())]
            sub_exemplar_z[s, k] = tr["z"][ex_idx].half()

    pl = {
        "k_sub": k_sub,
        "feat_dim": 417,
        "raw_mean": raw_mean.squeeze(0),
        "raw_std": raw_std.squeeze(0),
        "norm_417_all": norm_417.half(),
        "sub_raw417": sub_raw417,
        "sub_scene": sub_scene,
        "sub_exemplar_z": sub_exemplar_z,
        "core_idx_per_style": core_idx_per_style,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    atomic_save(pl, bank_p)
    print(f"[Phase0 Bank] Built uncompressed K=8 417D bank in {pl['wall_sec']:.1f}s -> {bank_p}", flush=True)
    return pl


@torch.no_grad()
def _eval_scout_arm(
    arm_name: str,
    model,
    *,
    is_q32: bool,
    branches: str,
    tau0: float,
    z_e_750: torch.Tensor,
    y16_750: torch.Tensor,
    d16_750: torch.Tensor,
    q32_750: torch.Tensor,
    tid_750: torch.Tensor,
    eps_750: torch.Tensor,
    tasks: list[dict],
    bank: dict,
    dec,
    steps: int = 6,
    device: str = "cuda",
) -> dict:
    m_dir = OUT / "measured" / arm_name
    if (m_dir / "summary_v29.json").exists():
        return run_measure_v29(arm_name, device=device)

    solver = dict(D5_SOLVER, tau_min=tau0, tau_hi=tau0, steps=steps, wc_fig=1.15, wc_abs=1.15,
                  ws_fig=3.9, wsp_fig_late=2.4, wsp_abs=4.8, lscale_abs=0.44, rescale_phi=0.48)
    gate = GateConfig(mode="fixed", fixed_g=0.45)
    cfg = CFGConfig(branches=branches, rescale_phi=0.48)

    writer = RawWriterV29(arm_name, dec=dec, device=device)
    for st in range(0, len(tasks), 32):
        sl = slice(st, min(st + 32, len(tasks)))
        B = sl.stop - sl.start
        ti = tid_750[sl].to(device)
        yb = y16_750[sl].to(device).float()
        db = d16_750[sl].to(device).float()
        qb = q32_750[sl].to(device).float()
        ep = eps_750[sl].to(device).float()
        ze = z_e_750[sl].to(device).float() if tau0 > 0.0 else None

        if is_q32:
            cfg_kw = dict(tau_min=tau0, tau_hi=tau0, ws_fig=3.9 if branches == "full" else 4.2,
                          wsp_fig_late=2.4, wsp_abs=4.8, wc_fig=1.15, wc_abs=1.15, lscale_abs=0.44, rescale_phi=0.48)
            full_set = set(range(steps)) if branches == "full" else set()
            z_out = _integrate_q32_seg(model, ze, ep, yb, db, qb, ti, bank, steps=steps, full_steps=full_set, cfg_kw=cfg_kw)
        else:
            _, u_style = match_scene_submode(db, ti, bank)
            g_v = torch.full((B,), 0.45, device=device)
            lscale = torch.full((B,), 0.44 + (1.0 - 0.44) * 0.45, device=device)
            tau_v = torch.full((B,), tau0, device=device)
            content = {"y_in": yb, "d_in": db}
            z0 = make_initial_state(ep, ze, tau_v)
            vel_fn = lambda zz, prog: predict_guided_velocity(
                model, zz, tau_v + prog * (1.0 - tau_v), content, ti, u_style, lscale, g_v, cfg, solver, prog
            )
            z_out = rk2_integrate(vel_fn, z0, tau_v, steps)
        writer.write_batch(z_out, tasks[sl])
    writer.finalize(arm=arm_name, tau0=tau0, branches=branches, is_q32=is_q32, steps=steps)
    return run_measure_v29(arm_name, device=device)


def run_phase0(device: str = "cuda") -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V29)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    ecore_pack = build_or_load_ecore_zE_750(device=device)
    z_e_750 = ecore_pack["z_E"]
    raw_bank = build_or_load_raw_k8_bank(device=device)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    old_bank = load_cache("runs/v20/cache/core_knn_bank.pt")
    tasks, z_src, _ = tasks_and_sources()
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    w_luma = v18["luma_proj"]["w"].float()
    b_luma = v18["luma_proj"]["b"].float()
    y16_750 = project_latent_y16_lcn(z_src.float(), w_luma, b_luma)
    d16_750 = ts["dino_16"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    dec = load_s10_decoder(device)

    peak_m = SLFUNet(base_dim=144, u_dim=128).to(device).eval().requires_grad_(False)
    peak_m.load_state_dict(torch.load(PEAK1500_CKPT, map_location="cpu", weights_only=False)["ema"], strict=True)

    q32_m = make_bottleneck_net(32).to(device).eval().requires_grad_(False)
    q32_m.load_state_dict(torch.load(Q32_FLAGSHIP_CKPT, map_location="cpu", weights_only=False)["ema"], strict=True)

    taus = (0.55, 0.35, 0.15, 0.00)
    results = {}
    for tau0 in taus:
        t_tag = f"t{int(round(tau0 * 100)):02d}"
        results[f"Peak1500_full_{t_tag}"] = _eval_scout_arm(
            f"P0_Peak1500_full_{t_tag}", peak_m, is_q32=False, branches="full", tau0=tau0,
            z_e_750=z_e_750, y16_750=y16_750, d16_750=d16_750, q32_750=q32_750,
            tid_750=tid_750, eps_750=eps_750, tasks=tasks, bank=old_bank, dec=dec, device=device,
        )
        results[f"ICMEQ32_full_{t_tag}"] = _eval_scout_arm(
            f"P0_ICMEQ32_full_{t_tag}", q32_m, is_q32=True, branches="full", tau0=tau0,
            z_e_750=z_e_750, y16_750=y16_750, d16_750=d16_750, q32_750=q32_750,
            tid_750=tid_750, eps_750=eps_750, tasks=tasks, bank=old_bank, dec=dec, device=device,
        )
    for tau0 in (0.55, 0.35):
        t_tag = f"t{int(round(tau0 * 100)):02d}"
        results[f"ICMEQ32_csj_{t_tag}"] = _eval_scout_arm(
            f"P0_ICMEQ32_csj_{t_tag}", q32_m, is_q32=True, branches="cs_j", tau0=tau0,
            z_e_750=z_e_750, y16_750=y16_750, d16_750=d16_750, q32_750=q32_750,
            tid_750=tid_750, eps_750=eps_750, tasks=tasks, bank=old_bank, dec=dec, device=device,
        )

    del peak_m, q32_m, dec
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize historical V22 snap curve & Pool C verification
    v22_curve_p = ROOT / "runs/v22/t4s_snap_curve.json"
    v22_curve = read_json(v22_curve_p)["results"] if v22_curve_p.exists() else []
    pc = torch.load(POOL_C_PATH, map_location="cpu", weights_only=False)

    report = {
        "updated_utc": utc(),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "peak_vram_gb": round(assert_vram_budget(device=device, tag="phase0"), 3),
        "ecore": {
            "ckpt": ECORE_CKPT.name,
            "params": ecore_pack["ecore_params"],
            "lambda_zero_max_abs": ecore_pack["lambda_zero_max_abs"],
            "latency_4090": ecore_pack["latency_4090"],
        },
        "raw_k8_bank": {"feat_dim": raw_bank["feat_dim"], "k_sub": raw_bank["k_sub"], "wall_sec": raw_bank["wall_sec"]},
        "pool_C_ready": {"pairs": int(len(pc["tid"])), "has_q32": "q_32" in pc, "styles": {0: int((pc["tid"] == 0).sum()), 4: int((pc["tid"] == 4).sum())}},
        "scout_arms": results,
        "v22_snap_curve": v22_curve,
    }
    save_json(OUT / "phase0_report.json", report)
    print(f"[Phase0 DONE] elapsed={report['elapsed_min']} min -> {OUT / 'phase0_report.json'}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="V29 Phase 0: E-Core -> Old Flow Scout & Forensics")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run_phase0(device=args.device)


if __name__ == "__main__":
    main()
