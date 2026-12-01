"""Phase 3 (7.5–10.0h) & Phase 4 (10.0–12.0h): Dual-Seed P* + 4-Step Time-Shift Speedup + 10-Point Audit."""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import (
    ECORE_CKPT,
    OUT,
    SEED_V29,
    RawWriterV29,
    assert_vram_budget,
    run_measure_v29,
)
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_ecore_zE_750, build_or_load_raw_k8_bank
from exp.v29_biglittle.phase1_train import train_pcore_arm
from exp.v29_biglittle.phase2_tune import PCORE_HANDOFF_S, default_knob_schedule, integrate_pcore_trajectory
from src.eval.metrics import paired_cluster_ci
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import read_json, sanitize_cuda_env, save_json, seed_all, utc


FULL_10_POINTS = (0.00, 0.25, 0.40, 0.60, 0.75, 0.85, 1.00, 1.25, 1.35, 1.50)


@torch.no_grad()
def eval_biglittle_system(
    sys_tag: str,
    pcore_ckpt: Path,
    *,
    points: tuple[float, ...] = FULL_10_POINTS,
    pcore_steps: int = 5,
    pcore_solver: str = "rk2",
    time_shift: float = 1.0,
    force_levels: tuple[str, ...] = (),
    include_wrong_s085: bool = True,
    device: str = "cuda",
) -> dict:
    """Evaluate unified big.LITTLE system across s in [0, 1.50] + counterfactual wrong controls."""
    ec_saved = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_saved["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_saved["priors"].items()}
    ecore = build_student_model(ec_saved.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_saved["ema"], strict=True)

    pc_saved = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    use_gamma = bool(pc_saved.get("use_gamma", False))
    pcore = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=use_gamma, normalize_u=bool(pc_saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_saved["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    sid_750 = torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long)
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    wrong_tid = pick_wrong_cross_tid(sid_750, tid_750)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    c64_750 = ts["c_64"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    # Cache E-Core drafts on-demand by (lambda, is_wrong) so P-Core consumes coupled lambda_draft(s)
    ze_corr = build_or_load_ecore_zE_750(device=device)["z_E"]
    draft_cache: dict[tuple[float, bool], torch.Tensor] = {(1.0, False): ze_corr}

    def _get_draft_pool(lam: float, is_wrong: bool) -> torch.Tensor:
        key = (round(float(lam), 3), bool(is_wrong))
        if key not in draft_cache:
            labels = wrong_tid if is_wrong else tid_750
            chunks = []
            lam_val = key[0]
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                zo = ecore(
                    z_src[sl].to(device).float(), c64_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                    labels[sl].to(device), torch.full((sl.stop - sl.start,), lam_val, device=device),
                    raw_stats, priors, noise=eps_750[sl].to(device).float(),
                )
                chunks.append(zo.cpu().half())
            draft_cache[key] = torch.cat(chunks, 0)
        return draft_cache[key]

    eval_items = [(f"s{int(round(s*100)):03d}", s, False) for s in points]
    if include_wrong_s085:
        eval_items.append(("s085_wrong", 0.85, True))
    eval_items += [("s100_wrong", 1.00, True), ("s150_wrong", 1.50, True)]

    out = {}
    max_s0_err = 0.0
    force_set = set(force_levels)
    for tag_s, s_val, is_wrong in eval_items:
        arm = f"{sys_tag}_{tag_s}"
        m_dir = OUT / "measured" / arm
        if tag_s not in force_set and (m_dir / "summary_v29.json").exists():
            out[tag_s] = run_measure_v29(arm, device=device)
            continue
        if tag_s in force_set:
            import shutil
            shutil.rmtree(m_dir, ignore_errors=True)
            shutil.rmtree(OUT / "raw" / arm, ignore_errors=True)
        labels = wrong_tid if is_wrong else tid_750
        writer = RawWriterV29(arm, dec=dec, device=device)

        if s_val > PCORE_HANDOFF_S:
            kw_s = default_knob_schedule(s_val, use_gamma=use_gamma)
            ze_pool = _get_draft_pool(kw_s["draft_lambda"], is_wrong) if kw_s["tau0"] > 0.0 else None
        else:
            kw_s = {}
            ze_pool = None

        for st in range(0, len(tasks), 32):
            sl = slice(st, min(st + 32, len(tasks)))
            ti = labels[sl].to(device)
            ep = eps_750[sl].to(device).float()
            if s_val <= PCORE_HANDOFF_S:
                zs = z_src[sl].to(device).float()
                st_v = torch.full((len(zs),), float(s_val), device=device)
                zo = ecore(zs, c64_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                           ti, st_v, raw_stats, priors, noise=ep)
                if s_val == 0.0:
                    max_s0_err = max(max_s0_err, float((zo - zs).abs().max().item()))
            else:
                u_st = match_raw_k8_submode(d16_750[sl].to(device).float(), ti, raw_bank)
                ze = ze_pool[sl].to(device).float() if (ze_pool is not None and kw_s["tau0"] > 0.0) else None
                zo = integrate_pcore_trajectory(
                    pcore, ze, ep, y16_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                    ti, u_st, steps=pcore_steps, solver=pcore_solver, time_shift=time_shift, **kw_s,
                )
            writer.write_batch(zo, tasks[sl])
        writer.finalize(arm=arm, s=s_val, wrong=is_wrong, pcore_steps=pcore_steps,
                        schedule=(kw_s if kw_s else None),
                        lambda_zero_max_abs=(max_s0_err if s_val == 0.0 else None))
        row = run_measure_v29(arm, device=device)
        if s_val == 0.0:
            row["lambda_zero_max_abs"] = max_s0_err
        out[tag_s] = row

    # Measure unified throughput (E-Core + P-Core + S10B) on 4090 at b=1 and b=16
    lat = {}
    for bs in (1, 16):
        zs = z_src[:bs].to(device).float()
        c64 = c64_750[:bs].to(device).float()
        q32 = q32_750[:bs].to(device).float()
        y16 = y16_750[:bs].to(device).float()
        d16 = d16_750[:bs].to(device).float()
        ti = tid_750[:bs].to(device)
        ep = eps_750[:bs].to(device).float()
        kw = default_knob_schedule(1.25, use_gamma=use_gamma)

        # Warmup
        for _ in range(5):
            ze = ecore(zs, c64, q32, ti, torch.ones(bs, device=device), raw_stats, priors, noise=ep)
            u_st = match_raw_k8_submode(d16, ti, raw_bank)
            zo = integrate_pcore_trajectory(pcore, ze, ep, y16, q32, ti, u_st,
                                            steps=pcore_steps, solver=pcore_solver, time_shift=time_shift, **kw)
            _ = decode_s10(dec, zo, batch=bs, output_cpu=False)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            ze = ecore(zs, c64, q32, ti, torch.ones(bs, device=device), raw_stats, priors, noise=ep)
            _ = decode_s10(dec, ze, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        ec_ms = (time.perf_counter() - t0) * 1000.0 / (20 * bs)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(20):
            ze = ecore(zs, c64, q32, ti, torch.ones(bs, device=device), raw_stats, priors, noise=ep)
            u_st = match_raw_k8_submode(d16, ti, raw_bank)
            zo = integrate_pcore_trajectory(pcore, ze, ep, y16, q32, ti, u_st,
                                            steps=pcore_steps, solver=pcore_solver, time_shift=time_shift, **kw)
            _ = decode_s10(dec, zo, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        pc_ms = (time.perf_counter() - t1) * 1000.0 / (20 * bs)
        lat[f"b{bs}"] = {
            "ecore_e2e_ms": round(ec_ms, 2),
            "ecore_img_per_s": round(1000.0 / ec_ms, 1),
            "pcore_e2e_ms": round(pc_ms, 2),
            "pcore_img_per_s": round(1000.0 / pc_ms, 1),
        }

    del ecore, pcore, dec
    gc.collect()
    torch.cuda.empty_cache()
    return {"levels": out, "latency_4090": lat, "lambda_zero_max_abs": max_s0_err}


def run_phase3_and_4(
    *,
    use_pool_c: bool = True,
    use_swd: bool = True,
    use_gamma: bool = True,
    normalize_u: bool = True,
    lr: float = 3.0e-4,
    best_snap_step: int = 3500,
    updates: int = 5000,
    stop_after_last_snap: bool = True,
    pcore_steps: int = 6,
    pcore_solver: str = "dpm2m",
    time_shift: float = 1.0,
    device: str = "cuda",
) -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V29 + 300)
    t0 = time.monotonic()

    # Phase 3: Dual-seed P* (seed0 + seed1) + 4/5-step Time-Shift speedup check
    s0_rep = train_pcore_arm(
        "PStar_seed0", use_pool_c=use_pool_c, use_swd=use_swd, use_gamma=use_gamma,
        normalize_u=normalize_u, lr=lr, updates=updates, snaps=(best_snap_step,),
        stop_after_last_snap=stop_after_last_snap, seed_offset=10, device=device,
    )
    s1_rep = train_pcore_arm(
        "PStar_seed1", use_pool_c=use_pool_c, use_swd=use_swd, use_gamma=use_gamma,
        normalize_u=normalize_u, lr=lr, updates=updates, snaps=(best_snap_step,),
        stop_after_last_snap=stop_after_last_snap, seed_offset=20, device=device,
    )

    ck_s0 = OUT / f"pcore/PStar_seed0/PStar_seed0_s{best_snap_step}.pt"
    ck_s1 = OUT / f"pcore/PStar_seed1/PStar_seed1_s{best_snap_step}.pt"

    # Phase 3 Speedup check on seed0: 4/5/6-step DPM-2M vs 6-step RK2 on key levels
    speedup = {}
    for solv, st_n, ts_val in (("dpm2m", 4, 1.0), ("dpm2m", 5, 1.0), ("dpm2m", 6, 1.0), ("rk2", 6, 1.0)):
        speedup[f"{solv}_st{st_n}"] = eval_biglittle_system(
            f"P3_speed_{solv}_st{st_n}", ck_s0, points=(1.00, 1.25, 1.50),
            pcore_steps=st_n, pcore_solver=solv, time_shift=ts_val, device=device,
        )

    # Phase 4: Full 10-point big.LITTLE audit on both seed0 & seed1
    sys_s0 = eval_biglittle_system("V29_Final_seed0", ck_s0, pcore_steps=pcore_steps, pcore_solver=pcore_solver,
                                 time_shift=time_shift, device=device)
    sys_s1 = eval_biglittle_system("V29_Final_seed1", ck_s1, pcore_steps=pcore_steps, pcore_solver=pcore_solver,
                                 time_shift=time_shift, device=device)

    # Paired cluster bootstrap CI between seed0 and seed1 on key levels
    ci = {}
    for lvl in ("s075", "s085", "s100", "s125", "s150"):
        r0 = read_json(OUT / "measured" / f"V29_Final_seed0_{lvl}" / "eval.json")["rows"]
        r1 = read_json(OUT / "measured" / f"V29_Final_seed1_{lvl}" / "eval.json")["rows"]
        ci[f"seed0_minus_seed1_{lvl}"] = paired_cluster_ci(r0, r1)

    audit = {
        "updated_utc": utc(),
        "total_elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "peak_vram_gb": round(assert_vram_budget(device=device, tag="phase3_4"), 3),
        "config": {
            "use_pool_c": use_pool_c, "use_swd": use_swd, "use_gamma": use_gamma,
            "normalize_u": normalize_u, "lr": lr, "updates": updates,
            "best_snap_step": best_snap_step, "pcore_steps": pcore_steps,
            "pcore_solver": pcore_solver, "time_shift": time_shift,
        },
        "speedup_check": speedup,
        "seed0": sys_s0,
        "seed1": sys_s1,
        "seed_ci": ci,
    }
    save_json(OUT / "phase4_final_audit.json", audit)
    print(f"[Phase3+4 DONE] elapsed={audit['total_elapsed_min']}m -> {OUT / 'phase4_final_audit.json'}", flush=True)
    return audit


def refresh_final_unified_schedule(
    *,
    best_snap_step: int = 3500,
    pcore_steps: int = 6,
    pcore_solver: str = "dpm2m",
    time_shift: float = 1.0,
    force_levels: tuple[str, ...] = ("s075", "s085", "s100", "s085_wrong", "s100_wrong"),
    device: str = "cuda",
) -> dict:
    """Zero-retraining refresh of changed mid-range V29_Final levels & phase4_final_audit.json."""
    sanitize_cuda_env()
    seed_all(SEED_V29 + 300)
    t0 = time.monotonic()

    ck_s0 = OUT / f"pcore/PStar_seed0/PStar_seed0_s{best_snap_step}.pt"
    ck_s1 = OUT / f"pcore/PStar_seed1/PStar_seed1_s{best_snap_step}.pt"
    sys_s0 = eval_biglittle_system(
        "V29_Final_seed0", ck_s0, pcore_steps=pcore_steps, pcore_solver=pcore_solver,
        time_shift=time_shift, force_levels=force_levels, device=device,
    )
    sys_s1 = eval_biglittle_system(
        "V29_Final_seed1", ck_s1, pcore_steps=pcore_steps, pcore_solver=pcore_solver,
        time_shift=time_shift, force_levels=force_levels, device=device,
    )

    ci = {}
    for lvl in ("s075", "s085", "s100", "s125", "s150"):
        r0 = read_json(OUT / "measured" / f"V29_Final_seed0_{lvl}" / "eval.json")["rows"]
        r1 = read_json(OUT / "measured" / f"V29_Final_seed1_{lvl}" / "eval.json")["rows"]
        ci[f"seed0_minus_seed1_{lvl}"] = paired_cluster_ci(r0, r1)

    audit_p = OUT / "phase4_final_audit.json"
    audit = read_json(audit_p) if audit_p.exists() else {}
    audit["updated_utc"] = utc()
    audit["refresh_elapsed_min"] = round((time.monotonic() - t0) / 60.0, 2)
    audit["handoff_s"] = PCORE_HANDOFF_S
    audit["schedule_version"] = "unified_v2_coupled_draft_phi0_mid"
    audit["seed0"] = sys_s0
    audit["seed1"] = sys_s1
    audit["seed_ci"] = ci
    save_json(audit_p, audit)
    print(f"[Refresh V29_Final DONE] elapsed={audit['refresh_elapsed_min']}m -> {audit_p}", flush=True)
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="V29 Phase 3 & 4: Dual-Seed & Full 10-Point Delivery")
    ap.add_argument("--no-pool-c", action="store_true")
    ap.add_argument("--no-swd", action="store_true")
    ap.add_argument("--no-gamma", action="store_true")
    ap.add_argument("--no-norm-u", action="store_true")
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--best-snap", type=int, default=3500)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--pcore-steps", type=int, default=6)
    ap.add_argument("--pcore-solver", default="dpm2m")
    ap.add_argument("--time-shift", type=float, default=1.0)
    ap.add_argument("--refresh-final", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.refresh_final:
        refresh_final_unified_schedule(
            best_snap_step=args.best_snap, pcore_steps=args.pcore_steps,
            pcore_solver=args.pcore_solver, time_shift=args.time_shift, device=args.device,
        )
        return
    run_phase3_and_4(
        use_pool_c=not args.no_pool_c,
        use_swd=not args.no_swd,
        use_gamma=not args.no_gamma,
        normalize_u=not args.no_norm_u,
        lr=args.lr,
        best_snap_step=args.best_snap,
        updates=args.updates,
        stop_after_last_snap=not args.no_early_stop,
        pcore_steps=args.pcore_steps,
        pcore_solver=args.pcore_solver,
        time_shift=args.time_shift,
        device=args.device,
    )


if __name__ == "__main__":
    main()
