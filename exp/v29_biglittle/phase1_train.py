"""Phase 1 (1.0–5.0h): 4-Arm Clean 22M Q32-PCore-Flow Training & Multi-Snapshot Ablation (P1–P4)."""
from __future__ import annotations

import argparse
import copy
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from exp.v18 import tasks_and_sources
from src.model.blocks import coarse_y16_lcn, project_latent_y16_lcn
from exp.v20.submode_patchswd import MultiScalePatchSWDExtractor, sliced_wasserstein_1d
from exp.v22.core import CFGConfig, D5_SOLVER
from exp.v27_single.bare_q32 import load_cache
from exp.v27_single.train_prism1plus import haar_signature
from src.model.student import PixelBridgeV28
from src.train.core.support.pcore_helpers import _HighTEndpointSWDCritic, _blur_or_drop_y16, _build_style_counts, _pseudo_huber_velocity
from exp.v29_biglittle import (
    OUT,
    POOL_C_PATH,
    SEED_V29,
    RawWriterV29,
    assert_vram_budget,
    atomic_save,
    run_measure_v29,
)
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_ecore_zE_750, build_or_load_raw_k8_bank
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


# 3 benchmark knob probes across Phase 1 snapshots: s in {1.00, 1.25, 1.50}
PHASE1_PROBES = {
    "s100": dict(tau0=0.45, ws=2.8, wc=1.6, wsp=1.8, rescale_phi=0.48, gamma=1.00),
    "s125": dict(tau0=0.22, ws=4.0, wc=1.2, wsp=2.6, rescale_phi=0.55, gamma=0.80),
    "s150": dict(tau0=0.00, ws=5.2, wc=0.8, wsp=4.2, rescale_phi=0.65, gamma=0.35),
}








@torch.no_grad()
def infer_pcore_batch(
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
    rescale_phi: float = 0.55,
    gamma: float = 1.0,
    steps: int = 6,
    lscale: float = 0.70,
    use_heun: bool = False,
) -> torch.Tensor:
    """Pure-forward 4-branch Dual-CFG integration for 22M PCoreSLFUNet."""
    dev = eps.device
    B = len(eps)
    tau_v = torch.full((B,), float(tau0), device=dev)
    if tau0 <= 0.0 or ze is None:
        z = eps.clone()
        tau_v = torch.zeros(B, device=dev)
    else:
        z = (1.0 - tau0) * eps + tau0 * ze

    f0 = torch.zeros(B, dtype=torch.bool, device=dev)
    f1 = torch.ones(B, dtype=torch.bool, device=dev)
    ls = torch.full((B,), float(lscale), device=dev)
    ls0 = torch.zeros(B, device=dev)
    g_t = torch.full((B,), float(gamma), device=dev) if model.use_gamma else None

    z4_y = y16.repeat(4, 1, 1, 1)
    z4_q = q32.repeat(4, 1, 1, 1)
    s4 = tid.repeat(4)
    u4 = u_style.repeat(4, 1)
    ds4 = torch.cat([f0, f0, f1, f1], 0)
    dc4 = torch.cat([f0, f1, f0, f1], 0)
    lsc4 = torch.cat([ls, ls0, ls, ls0], 0)
    g4 = g_t.repeat(4) if g_t is not None else None

    def _vel(zz: torch.Tensor, t_scalar: torch.Tensor, prog: float) -> torch.Tensor:
        with bf16_autocast(str(dev)):
            v_sc, v_s0, v_0c, v_00 = model(
                zz.repeat(4, 1, 1, 1), z4_y, z4_q, s4, u4, t_scalar.repeat(4),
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

    dt = (1.0 - tau_v).view(B, 1, 1, 1) / float(steps)
    for i in range(steps):
        p1 = i / float(steps)
        t1 = tau_v + p1 * (1.0 - tau_v)
        v1 = _vel(z, t1, p1)
        if use_heun:
            p2 = (i + 1) / float(steps)
            t2 = tau_v + p2 * (1.0 - tau_v)
            v2 = _vel(z + dt * v1, t2, p2)
            z = z + 0.5 * dt * (v1 + v2)
        else:
            p_m = (i + 0.5) / float(steps)
            t_m = tau_v + p_m * (1.0 - tau_v)
            v2 = _vel(z + 0.5 * dt * v1, t_m, p_m)
            z = z + dt * v2
    return z


@torch.no_grad()
def evaluate_pcore_snapshot(
    arm_tag: str,
    ckpt_path: Path,
    *,
    probes: dict | None = None,
    steps: int = 6,
    device: str = "cuda",
) -> dict:
    probes = probes or PHASE1_PROBES
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=bool(saved.get("use_gamma", False)),
        normalize_u=bool(saved.get("normalize_u", False)),
    ).to(device).eval().requires_grad_(False)
    model.load_state_dict(saved["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device=device)
    ze_pack = build_or_load_ecore_zE_750(device=device)
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    q32_750 = c21["test750"]["q32"].float()
    z_e_750 = ze_pack["z_E"]
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    out = {}
    for pname, cfg in probes.items():
        full_arm = f"{arm_tag}_{pname}"
        if (OUT / "measured" / full_arm / "summary_v29.json").exists():
            out[pname] = run_measure_v29(full_arm, device=device)
            continue
        writer = RawWriterV29(full_arm, dec=dec, device=device)
        for st in range(0, len(tasks), 32):
            sl = slice(st, min(st + 32, len(tasks)))
            ti = tid_750[sl].to(device)
            db = d16_750[sl].to(device).float()
            u_st = match_raw_k8_submode(db, ti, raw_bank)
            ze = z_e_750[sl].to(device).float() if cfg["tau0"] > 0.0 else None
            zo = infer_pcore_batch(
                model, ze, eps_750[sl].to(device).float(), y16_750[sl].to(device).float(),
                q32_750[sl].to(device).float(), ti, u_st,
                tau0=cfg["tau0"], ws=cfg["ws"], wc=cfg["wc"], wsp=cfg["wsp"],
                rescale_phi=cfg.get("rescale_phi", 0.55), gamma=cfg.get("gamma", 1.0),
                steps=steps, lscale=cfg.get("lscale", 0.72),
            )
            writer.write_batch(zo, tasks[sl])
        writer.finalize(arm=full_arm, probe=cfg)
        out[pname] = run_measure_v29(full_arm, device=device)

    del model, dec
    gc.collect()
    torch.cuda.empty_cache()
    return out




def train_pcore_arm(
    arm_name: str,
    *,
    use_pool_c: bool = False,
    use_swd: bool = False,
    use_gamma: bool = False,
    normalize_u: bool = False,
    updates: int = 4000,
    batch_size: int = 128,
    lr: float = 2.2e-4,
    snaps: tuple[int, ...] | None = None,
    stop_after_last_snap: bool = False,
    seed_offset: int = 0,
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict:
    if snaps is None:
        snaps = (2000, 3500, 5000) if updates == 5000 else (1500, 2500, 4000)
    sanitize_cuda_env()
    seed_all(SEED_V29 + 100 + seed_offset)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats(device)

    run_dir = OUT / "pcore" / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    report_p = run_dir / "arm_report.json"
    if report_p.exists() and smoke_steps == 0:
        print(f"[{arm_name}] Reusing completed arm report.", flush=True)
        return read_json(report_p)

    raw_bank = build_or_load_raw_k8_bank(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()

    z_all = tr["z"]
    sid_all = tr["sid"].long()
    q32_all = c21["train"]["q32"]
    y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    norm417_all = raw_bank["norm_417_all"]
    sub_raw417 = raw_bank["sub_raw417"]
    core_cls = [ci.cpu().long() for ci in raw_bank["core_idx_per_style"]]
    all_cls = [(sid_all == s).nonzero(as_tuple=True)[0] for s in range(5)]

    pool_c = torch.load(POOL_C_PATH, map_location="cpu", weights_only=False) if use_pool_c else None
    if pool_c is not None:
        pc_y16 = coarse_y16_lcn(pool_c["y_64"].float()).half()
        pc_q32 = pool_c["q_32"]
        pc_zreal = pool_c["z_real"]
        pc_tid = pool_c["tid"].long()
        pc_ridx = pool_c["real_idx"].long()

    swd_critic = _HighTEndpointSWDCritic(device=device) if use_swd else None
    if swd_critic is not None:
        swd_critic.set_moment_scale(torch.cat([z_all[ci[:10]] for ci in core_cls], dim=0))

    model = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320, use_gamma=use_gamma, normalize_u=normalize_u,
    ).to(device)
    n_params = model.n_params()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1.0e-4)
    params_list = list(model.parameters())

    n_pc = int(round(batch_size * 0.15)) if use_pool_c else 0
    n_self = batch_size - n_pc
    self_counts = _build_style_counts(n_self)
    target_steps = smoke_steps if smoke_steps > 0 else updates
    t0 = time.monotonic()

    snap_paths: dict[int, Path] = {}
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
        u_ex = norm417_all[idx_self].to(device, non_blocking=True).float()

        if use_pool_c and pool_c is not None and n_pc > 0:
            p_pick = torch.randint(0, len(pc_tid), (n_pc,))
            z1 = torch.cat([z1, pc_zreal[p_pick].to(device, non_blocking=True).float()], dim=0)
            tid = torch.cat([tid, pc_tid[p_pick].to(device, non_blocking=True)], dim=0)
            q32 = torch.cat([q32, pc_q32[p_pick].to(device, non_blocking=True).float()], dim=0)
            y16 = torch.cat([y16, pc_y16[p_pick].to(device, non_blocking=True).float()], dim=0)
            u_ex = torch.cat([u_ex, norm417_all[pc_ridx[p_pick]].to(device, non_blocking=True).float()], dim=0)

        # 75% exact raw 417D painting stats + 25% K=8 sub-school centroid (zero FiberEncoder)
        sub_k = torch.randint(0, 8, (batch_size,))
        u_sub = sub_raw417[tid.cpu(), sub_k].to(device, non_blocking=True).float()
        use_exact = (torch.rand(batch_size, 1, device=device) < 0.75)
        u_in = torch.where(use_exact, u_ex, u_sub)

        # Regularize Q32 & randomly drop/blur y16_lcn (40% prob) to break brightness-edge source lock
        q32_aug = q32 + 0.06 * torch.randn_like(q32)
        q32_aug = q32_aug - q32_aug.mean(dim=(2, 3), keepdim=True)
        y16_aug, y16_clean_m = _blur_or_drop_y16(y16, drop_prob=0.40)

        # Dual-CFG independent dropout: drop_c=30%, drop_s=15%
        ds = torch.rand(batch_size, device=device) < 0.15
        dc = torch.rand(batch_size, device=device) < 0.30
        lscale = torch.where(dc, torch.zeros(batch_size, device=device), 0.25 + 0.75 * torch.rand(batch_size, device=device))

        gamma_b = None
        if use_gamma:
            full_g = torch.rand(batch_size, device=device) < 0.40
            gamma_b = torch.where(full_g, torch.ones(batch_size, device=device), 0.15 + 0.85 * torch.rand(batch_size, device=device))

        z0 = torch.randn_like(z1)
        tau = torch.rand(batch_size, device=device)
        zt = (1.0 - tau).view(batch_size, 1, 1, 1) * z0 + tau.view(batch_size, 1, 1, 1) * z1
        target_v = z1 - z0

        opt.zero_grad(set_to_none=True)
        with bf16_autocast(device):
            pred_v = model(zt, y16_aug, q32_aug, tid, u_in, tau,
                           drop_style=ds, drop_content=dc, layout_scale=lscale, gamma=gamma_b)
            phuber = _pseudo_huber_velocity(pred_v, target_v, delta=0.05)
            z1_hat = (zt + (1.0 - tau).view(batch_size, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
            y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
            w_st = (tau > 0.25).float() * (~dc).float() * y16_clean_m.float()
            if gamma_b is not None:
                w_st = w_st * (gamma_b > 0.75).float()
            st_loss = ((y16_hat - y16).abs().mean(dim=(1, 2, 3)) * w_st).sum() / w_st.sum().clamp_min(1.0)
            loss_main = phuber + 0.10 * st_loss

        loss_main.backward()

        pix_val = 0.0
        if swd_critic is not None and step % 2 == 0:
            hi_idx = ((tau >= 0.60) & (tau <= 0.95) & (~dc)).nonzero().flatten()
            if len(hi_idx) >= 2:
                pick = hi_idx[:6]
                g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
                opt.zero_grad(set_to_none=True)

                pg_s = torch.Generator(device=device).manual_seed(SEED_V29 + 7000 + step)
                proj = tuple(torch.linalg.qr(torch.randn(c, 64, device=device, generator=pg_s), mode="reduced").Q for c in (64, 128, 256))
                with bf16_autocast(device):
                    pv_hi = model(zt[pick], y16_aug[pick], q32_aug[pick], tid[pick], u_in[pick], tau[pick],
                                  drop_style=ds[pick], drop_content=dc[pick], layout_scale=lscale[pick],
                                  gamma=(gamma_b[pick] if gamma_b is not None else None))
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

        if smoke_steps == 0 and step in snaps:
            sp = run_dir / f"{arm_name}_s{step}.pt"
            atomic_save(
                {"ema": ema.state_dict(), "step": step, "params": n_params, "use_gamma": use_gamma,
                 "normalize_u": normalize_u, "use_pool_c": use_pool_c, "use_swd": use_swd},
                sp,
            )
            snap_paths[step] = sp
            if stop_after_last_snap and step >= max(snaps):
                break

    vram_gb = assert_vram_budget(device=device, tag=arm_name)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    del model, opt, swd_critic, ema
    gc.collect()
    torch.cuda.empty_cache()

    if smoke_steps > 0:
        return {"arm": arm_name, "params": n_params, "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min}

    snap_evals = {}
    for st_k, sp in snap_paths.items():
        probes = dict(PHASE1_PROBES)
        if not use_gamma:
            probes = {k: dict(v, gamma=1.0) for k, v in probes.items()}
        snap_evals[f"s{st_k}"] = evaluate_pcore_snapshot(f"{arm_name}_s{st_k}", sp, probes=probes, device=device)

    rep = {
        "updated_utc": utc(),
        "arm": arm_name,
        "params": n_params,
        "use_pool_c": use_pool_c,
        "use_swd": use_swd,
        "use_gamma": use_gamma,
        "normalize_u": normalize_u,
        "lr": lr,
        "updates": updates,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "snapshots": snap_evals,
    }
    save_json(report_p, rep)
    print(f"[{arm_name} DONE] train={elapsed_min}m vram={vram_gb:.2f}GB -> {report_p}", flush=True)
    return rep


def run_phase1(arms: str = "P1,P2,P2b,P3,P4", updates: int = 4000, smoke: bool = False, device: str = "cuda") -> dict:
    selected = [a.strip() for a in arms.split(",") if a.strip()]
    cfgs = {
        "P1": ("P1_CleanQ32_K8", dict(use_pool_c=False, use_swd=False, use_gamma=False, normalize_u=False, lr=2.2e-4, seed_offset=1)),
        "P2": ("P2_CrossDebias_PoolC", dict(use_pool_c=True, use_swd=False, use_gamma=False, normalize_u=False, lr=2.2e-4, seed_offset=2)),
        "P2b": ("P2b_CrossDebias_NormU", dict(use_pool_c=True, use_swd=False, use_gamma=False, normalize_u=True, lr=3.0e-4, seed_offset=5)),
        "P3": ("P3_HighT_EndpointSWD", dict(use_pool_c=True, use_swd=True, use_gamma=False, normalize_u=True, lr=3.0e-4, seed_offset=3)),
        "P4": ("P4_ContinuousAbstract", dict(use_pool_c=True, use_swd=True, use_gamma=True, normalize_u=True, lr=3.0e-4, seed_offset=4)),
    }
    out = {}
    for key in selected:
        name, kw = cfgs[key]
        out[key] = train_pcore_arm(name, updates=updates, smoke_steps=(12 if smoke else 0), device=device, **kw)
    if not smoke:
        save_json(OUT / "phase1_summary.json", {"updated_utc": utc(), "arms": out})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="V29 Phase 1: 4-Arm 22M PCore Ablation")
    ap.add_argument("--arms", default="P1,P2,P3,P4")
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_phase1(arms=args.arms, updates=args.updates, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
