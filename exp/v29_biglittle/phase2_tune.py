"""Phase 2 (5.0–7.5h): Zero-retraining P-Core Solver/CFG-Rescale/Trajectory Calibration for s in (0.75, 1.50]."""
from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import torch

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v29_biglittle import OUT, SEED_V29, RawWriterV29, assert_vram_budget, run_measure_v29
from src.model.p_core import PCoreSLFUNet, match_raw_k8_submode
from src.train.core.support.p_schedule import default_knob_schedule
from exp.v29_biglittle.phase0_scout import build_or_load_ecore_zE_750, build_or_load_raw_k8_bank
from src.utils import load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


@torch.no_grad()
def integrate_pcore_trajectory(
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
    rescale_phi: float = 0.65,
    gamma: float = 1.0,
    lscale: float = 0.72,
    steps: int = 6,
    solver: str = "rk2",
    time_shift: float = 1.0,
    draft_lambda: float | None = None,
) -> torch.Tensor:
    """Flexible zero-retraining P-Core ODE integrator supporting RK2 / Heun / DPM-2M and Time-Shift."""
    _ = draft_lambda  # Selected upstream when generating draft latent ze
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

    def _vel(zz: torch.Tensor, t_scalar: torch.Tensor, prog: float) -> torch.Tensor:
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

    # Non-uniform time-shift grid in [0, 1]: u_i -> warp(u_i) -> tau_i = tau0 + warp*(1-tau0)
    lin = torch.linspace(0.0, 1.0, steps + 1, device=dev)
    if abs(time_shift - 1.0) > 1e-4:
        warped = (time_shift * lin) / (1.0 + (time_shift - 1.0) * lin)
    else:
        warped = lin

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
            tm = tau_v + pm * (1.0 - tau_v)
            v2 = _vel(z + 0.5 * dt * v1, tm, pm)
            z = z + dt * v2
        elif solver == "heun":
            v1 = _vel(z, t0, p0)
            t1 = tau_v + p1 * (1.0 - tau_v)
            v2 = _vel(z + dt * v1, t1, p1)
            z = z + 0.5 * dt * (v1 + v2)
        elif solver == "dpm2m":
            v1 = _vel(z, t0, p0)
            if prev_v is None:
                pm = 0.5 * (p0 + p1)
                tm = tau_v + pm * (1.0 - tau_v)
                v2 = _vel(z + 0.5 * dt * v1, tm, pm)
                z = z + dt * v2
            else:
                dp_prev = float(warped[i].item() - warped[i - 1].item())
                r = dp / max(dp_prev, 1e-5)
                v_corr = v1 + 0.5 * r * (v1 - prev_v)
                z = z + dt * v_corr
            prev_v = v1
        else:
            raise ValueError(f"Unknown solver: {solver}")
    return z


PCORE_HANDOFF_S = 0.60

# (s, draft_lambda, tau0, ws, wc, wsp, rescale_phi, gamma, lscale)
_SCHEDULE_KNOTS = (
    (0.60, 0.500, 0.8400, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (0.75, 0.600, 0.7800, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (0.85, 0.750, 0.7500, 3.500, 3.000, 1.925, 0.000, 1.000, 0.920),
    (1.00, 1.000, 0.6350, 2.508, 2.050, 1.500, 0.000, 1.000, 0.793),
    (1.05, 1.000, 0.6100, 2.650, 2.000, 1.600, 0.000, 1.000, 0.772),
    (1.15, 1.000, 0.5140, 3.130, 1.780, 1.960, 0.000, 0.920, 0.730),
    (1.25, 1.000, 0.4180, 3.610, 1.560, 2.320, 0.508, 0.840, 0.687),
    (1.30, 1.000, 0.3700, 3.850, 1.450, 2.500, 0.520, 0.800, 0.665),
    (1.35, 1.000, 0.2775, 4.288, 1.275, 3.012, 0.510, 0.662, 0.644),
    (1.50, 1.000, 0.0000, 5.600, 0.750, 4.550, 0.480, 0.250, 0.580),
)




def _eval_p2_cfg(
    tag: str, model: PCoreSLFUNet, ctx: dict, *, tau0: float, ws: float, wc: float, wsp: float,
    rescale_phi: float, gamma: float, lscale: float, steps: int, solver: str, time_shift: float = 1.0,
    device: str = "cuda",
) -> dict:
    if (OUT / "measured" / tag / "summary_v29.json").exists():
        return run_measure_v29(tag, device=device)
    writer = RawWriterV29(tag, dec=ctx["dec"], device=device)
    tasks = ctx["tasks"]
    for st in range(0, len(tasks), 32):
        sl = slice(st, min(st + 32, len(tasks)))
        ti = ctx["tid"][sl].to(device)
        u_st = match_raw_k8_submode(ctx["d16"][sl].to(device).float(), ti, ctx["raw_bank"])
        ze = ctx["z_E"][sl].to(device).float() if tau0 > 0.0 else None
        zo = integrate_pcore_trajectory(
            model, ze, ctx["eps"][sl].to(device).float(), ctx["y16"][sl].to(device).float(),
            ctx["q32"][sl].to(device).float(), ti, u_st,
            tau0=tau0, ws=ws, wc=wc, wsp=wsp, rescale_phi=rescale_phi, gamma=gamma,
            lscale=lscale, steps=steps, solver=solver, time_shift=time_shift,
        )
        writer.write_batch(zo, tasks[sl])
    writer.finalize(arm=tag, tau0=tau0, ws=ws, wc=wc, wsp=wsp, rescale_phi=rescale_phi,
                    gamma=gamma, steps=steps, solver=solver, time_shift=time_shift)
    return run_measure_v29(tag, device=device)


def run_phase2(pcore_ckpt: Path, *, compare_ckpt: Path | None = None, device: str = "cuda") -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V29 + 200)
    t0 = time.monotonic()

    saved = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    use_gamma = bool(saved.get("use_gamma", False))
    model = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=use_gamma, normalize_u=bool(saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tasks, z_src, _ = tasks_and_sources()
    ctx = {
        "tasks": tasks,
        "tid": torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long),
        "y16": project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float()),
        "d16": ts["dino_16"].float(),
        "q32": c21["test750"]["q32"].float(),
        "z_E": build_or_load_ecore_zE_750(device=device)["z_E"],
        "raw_bank": build_or_load_raw_k8_bank(device=device),
        "eps": torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED)),
        "dec": load_s10_decoder(device),
    }

    # 1) Solver & Step-count & Time-Shift sweep at s=1.25
    s125 = default_knob_schedule(1.25, use_gamma=use_gamma)
    solver_sweep = {}
    for solv in ("rk2", "heun", "dpm2m"):
        for st_n in (4, 6):
            tag = f"P2_solv_{solv}_{st_n}st"
            solver_sweep[f"{solv}_{st_n}"] = _eval_p2_cfg(
                tag, model, ctx, steps=st_n, solver=solv, **s125, device=device
            )
    solver_sweep["rk2_8"] = _eval_p2_cfg("P2_solv_rk2_8st", model, ctx, steps=8, solver="rk2", **s125, device=device)
    for st_n in (4, 5):
        for tsh in (1.20, 1.40):
            tag = f"P2_solv_rk2_{st_n}st_ts{int(round(tsh*100))}"
            solver_sweep[f"rk2_{st_n}_ts{int(round(tsh*100))}"] = _eval_p2_cfg(
                tag, model, ctx, steps=st_n, solver="rk2", time_shift=tsh, **s125, device=device
            )

    # 2) Anchor calibration for s=1.00 (targeting DINO-C>=0.58, Top1>=70%, Same>=93%)
    anchor_s100 = {}
    s100_cands = {
        "c1_t53": dict(tau0=0.53, ws=2.7, wc=1.9, wsp=1.5, rescale_phi=0.45, gamma=(1.0 if use_gamma else 1.0), lscale=0.82),
        "c2_t56": dict(tau0=0.56, ws=2.6, wc=2.1, wsp=1.5, rescale_phi=0.45, gamma=(1.0 if use_gamma else 1.0), lscale=0.84),
        "c3_t60": dict(tau0=0.60, ws=2.5, wc=2.2, wsp=1.4, rescale_phi=0.45, gamma=(1.0 if use_gamma else 1.0), lscale=0.86),
    }
    for k, kw in s100_cands.items():
        anchor_s100[k] = _eval_p2_cfg(f"P2_anc_s100_{k}", model, ctx, steps=6, solver="rk2", **kw, device=device)

    # 3) Anchor calibration for s=1.25 (targeting DINO-C 0.48-0.55, Top1>=80%, DINO-S>=0.58)
    anchor_s125 = {}
    s125_cands = {
        "c1_t30": dict(tau0=0.30, ws=3.8, wc=1.40, wsp=2.5, rescale_phi=0.55, gamma=(0.82 if use_gamma else 1.0), lscale=0.72),
        "c2_t36": dict(tau0=0.36, ws=3.8, wc=1.50, wsp=2.5, rescale_phi=0.55, gamma=(0.85 if use_gamma else 1.0), lscale=0.75),
        "c3_t40": dict(tau0=0.40, ws=3.6, wc=1.60, wsp=2.4, rescale_phi=0.55, gamma=(0.85 if use_gamma else 1.0), lscale=0.78),
    }
    for k, kw in s125_cands.items():
        anchor_s125[k] = _eval_p2_cfg(f"P2_anc_s125_{k}", model, ctx, steps=6, solver="rk2", **kw, device=device)

    # 4) CFG-Rescale phi + style-boost sweep at s=1.50 (pure noise tau0=0)
    phi_sweep = {}
    s150_base = default_knob_schedule(1.50, use_gamma=use_gamma)
    for phi in (0.48, 0.65, 0.78):
        kw = dict(s150_base, rescale_phi=phi)
        phi_sweep[f"phi_{int(phi*100)}"] = _eval_p2_cfg(
            f"P2_s150_phi{int(phi*100)}", model, ctx, steps=6, solver="rk2", **kw, device=device
        )
    phi_sweep["boost_w54_ts135"] = _eval_p2_cfg(
        "P2_s150_boost1", model, ctx, steps=6, solver="rk2", time_shift=1.35,
        tau0=0.0, ws=5.4, wc=0.95, wsp=4.6, rescale_phi=0.58,
        gamma=(0.45 if use_gamma else 1.0), lscale=0.62, device=device,
    )
    phi_sweep["boost_w50_g55_ts150"] = _eval_p2_cfg(
        "P2_s150_boost2", model, ctx, steps=6, solver="rk2", time_shift=1.50,
        tau0=0.0, ws=5.0, wc=1.05, wsp=4.8, rescale_phi=0.55,
        gamma=(0.55 if use_gamma else 1.0), lscale=0.65, device=device,
    )

    # 5) 6-point continuous trajectory calibration for s in (0.75, 1.50]
    traj_points = {}
    for s_val in (0.85, 1.00, 1.15, 1.25, 1.35, 1.50):
        kw = default_knob_schedule(s_val, use_gamma=use_gamma)
        tag = f"P2_traj_s{int(round(s_val*100)):03d}"
        traj_points[f"s{int(round(s_val*100)):03d}"] = _eval_p2_cfg(
            tag, model, ctx, steps=6, solver="rk2", **kw, device=device
        )

    # 6) Optional direct checkpoint comparison (e.g. P4_s3500 vs P4_s5000) on 3 benchmark points
    compare_points = {}
    if compare_ckpt is not None and Path(compare_ckpt).exists():
        sv2 = torch.load(compare_ckpt, map_location="cpu", weights_only=False)
        ug2 = bool(sv2.get("use_gamma", False))
        m2 = PCoreSLFUNet(
            base_dim=144, u_dim=417, cond_dim=320,
            use_gamma=ug2, normalize_u=bool(sv2.get("normalize_u", False)),
        ).to(device).eval().requires_grad_(False)
        m2.load_state_dict(sv2["ema"], strict=True)
        for key, kw in (("s100", s100_cands["c1_t53"]), ("s125", s125_cands["c2_t36"]),
                        ("s150", dict(tau0=0.0, ws=5.4, wc=0.95, wsp=4.6, rescale_phi=0.58,
                                      gamma=(0.45 if ug2 else 1.0), lscale=0.62))):
            tsh = 1.35 if key == "s150" else 1.0
            compare_points[key] = _eval_p2_cfg(
                f"P2_cmp_{key}", m2, ctx, steps=6, solver="rk2", time_shift=tsh, **kw, device=device
            )
        del m2

    del model, ctx["dec"]
    gc.collect()
    torch.cuda.empty_cache()

    rep = {
        "updated_utc": utc(),
        "pcore_ckpt": str(pcore_ckpt),
        "compare_ckpt": (str(compare_ckpt) if compare_ckpt else None),
        "use_gamma": use_gamma,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "peak_vram_gb": round(assert_vram_budget(device=device, tag="phase2"), 3),
        "solver_sweep": solver_sweep,
        "anchor_s100": anchor_s100,
        "anchor_s125": anchor_s125,
        "phi_sweep": phi_sweep,
        "trajectory_6pt": traj_points,
        "compare_points": compare_points,
    }
    save_json(OUT / "phase2_schedule.json", rep)
    print(f"[Phase2 DONE] elapsed={rep['elapsed_min']}m -> {OUT / 'phase2_schedule.json'}", flush=True)
    return rep


def verify_calibrated_traj(pcore_ckpt: Path, *, solver: str = "dpm2m", steps: int = 6, device: str = "cuda") -> dict:
    """Fast 6-point verification of the calibrated default_knob_schedule."""
    sanitize_cuda_env()
    seed_all(SEED_V29 + 201)
    saved = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    use_gamma = bool(saved.get("use_gamma", False))
    model = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=use_gamma, normalize_u=bool(saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tasks, z_src, _ = tasks_and_sources()
    ctx = {
        "tasks": tasks,
        "tid": torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long),
        "y16": project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float()),
        "d16": ts["dino_16"].float(),
        "q32": c21["test750"]["q32"].float(),
        "z_E": build_or_load_ecore_zE_750(device=device)["z_E"],
        "raw_bank": build_or_load_raw_k8_bank(device=device),
        "eps": torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED)),
        "dec": load_s10_decoder(device),
    }
    res = {}
    for s_val in (0.85, 1.00, 1.15, 1.25, 1.35, 1.50):
        kw = default_knob_schedule(s_val, use_gamma=use_gamma)
        tag = f"P2v_{solver}{steps}_s{int(round(s_val*100)):03d}"
        res[f"s{int(round(s_val*100)):03d}"] = _eval_p2_cfg(tag, model, ctx, steps=steps, solver=solver, **kw, device=device)
    save_json(OUT / "phase2_verified_traj.json", {"updated_utc": utc(), "solver": solver, "steps": steps, "traj": res})
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="V29 Phase 2: Solver, CFG-Rescale & Trajectory Calibration")
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--compare-ckpt", default=None, type=Path)
    ap.add_argument("--verify-traj", action="store_true")
    ap.add_argument("--solver", default="dpm2m")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.verify_traj:
        verify_calibrated_traj(args.ckpt, solver=args.solver, steps=args.steps, device=args.device)
    else:
        run_phase2(args.ckpt, compare_ckpt=args.compare_ckpt, device=args.device)


if __name__ == "__main__":
    main()
