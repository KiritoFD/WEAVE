"""Step 2B (~27 min train + 15m eval on 4090): Train 100% Zero-DINO 22.3M P-Core & run Full End-to-End Eval.
Uses Grayscale ConvNeXt-Tiny Stage-3 Stiefel Q32 + K=8 ConvNeXt-417D Style Bank + Zero-DINO E-Core Drafts.
Zero DINOv2 weights, caches, or features are touched anywhere in training or inference.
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
from exp.v27_single.bare_q32 import load_cache
from src.model.student import build_student_model
from exp.v29_biglittle import POOL_C_PATH, RawWriterV29, assert_vram_budget, atomic_save
from exp.v29_biglittle.pcore_model import PCoreSLFUNet
from exp.v29_biglittle.phase1_train import (
    _HighTEndpointSWDCritic,
    _blur_or_drop_y16,
    _build_style_counts,
    _pseudo_huber_velocity,
)
from exp.v29_biglittle.phase2_tune import default_knob_schedule, integrate_pcore_trajectory
from exp.v32_nodino import OUT, SEED_V32
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from src.train.core.e_core import train_ecore_nodino
from src.eval.runner import run_measure_subprocess
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import bf16_autocast, read_json, sanitize_cuda_env, save_json, seed_all, utc


@torch.no_grad()
def evaluate_pcore_nodino(
    pcore_ckpt: Path,
    ecore_ckpt: Path,
    *,
    tag: str = "PCore_NoDINO",
    levels: tuple[float, ...] = (0.60, 0.75, 0.85, 1.00, 1.25, 1.35, 1.50),
    device: str = "cuda",
) -> dict:
    assets = build_or_load_cnx_assets(device=device)
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    q32_750 = stiefel["test750"]["q32"].float()
    cnx_gray_750 = stiefel["test750"]["cnx_gray"].float()

    ec_sv = torch.load(ecore_ckpt, map_location="cpu", weights_only=False)
    raw_stats = ec_sv["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)

    pc_sv = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_sv["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    sid_750 = torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long)
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    c64_750 = ts["c_64"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    # Latency benchmark: E-Core + P-Core + S10 (with Zero DINO!)
    lat = {}
    for bs in (1, 16):
        kw85 = {k: v for k, v in default_knob_schedule(0.85, use_gamma=True).items() if k != "draft_lambda"}
        zb, cb, qb = z_src[:bs].to(device).float(), c64_750[:bs].to(device).float(), q32_750[:bs].to(device).float()
        yb, gb, tb, eb = y16_750[:bs].to(device).float(), cnx_gray_750[:bs].to(device).float(), tid_750[:bs].to(device), eps_750[:bs].to(device).float()
        lam = torch.full((bs,), 0.75, device=device)
        for _ in range(4):
            ze_b = ecore(zb, cb, qb, tb, lam, raw_stats, priors, noise=eb)
            u_b = match_cnx_k8_submode(gb, tb, cnx_bank)
            zo_b = integrate_pcore_trajectory(pcore, ze_b, eb, yb, qb, tb, u_b, steps=6, solver="dpm2m", **kw85)
            _ = decode_s10(dec, zo_b, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        for _ in range(12):
            ze_b = ecore(zb, cb, qb, tb, lam, raw_stats, priors, noise=eb)
            u_b = match_cnx_k8_submode(gb, tb, cnx_bank)
            zo_b = integrate_pcore_trajectory(pcore, ze_b, eb, yb, qb, tb, u_b, steps=6, solver="dpm2m", **kw85)
            _ = decode_s10(dec, zo_b, batch=bs, output_cpu=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t_s) * 1000.0 / (12 * bs)
        lat[f"b{bs}_ms"] = round(ms, 2)
        lat[f"b{bs}_ips"] = round(1000.0 / ms, 1)

    eval_specs = [(f"s{int(round(sv*100)):03d}", sv, False) for sv in levels] + [
        ("s085_wrong", 0.85, True),
        ("s150_wrong", 1.50, True),
    ]
    draft_cache: dict[tuple[float, bool], torch.Tensor] = {}
    out = {}

    for lvl_tag, sv, wrong in eval_specs:
        full_tag = f"{tag}_{lvl_tag}"
        m_dir = OUT / "measured" / full_tag
        if not (m_dir / "summary_v32.json").exists():
            kw = default_knob_schedule(sv, use_gamma=True)
            lam = round(float(kw["draft_lambda"]), 3)
            # s <= 0.60 uses 1-NFE E-Core directly (V29 handoff rule)
            use_ecore_direct = (sv <= 0.60)
            if (use_ecore_direct or kw["tau0"] > 0.0) and (lam, wrong) not in draft_cache:
                chunks = []
                for st in range(0, len(tasks), 32):
                    sl = slice(st, min(st + 32, len(tasks)))
                    ti = (
                        pick_wrong_cross_tid(sid_750[sl], tid_750[sl]).to(device)
                        if wrong else tid_750[sl].to(device)
                    )
                    chunks.append(ecore(
                        z_src[sl].to(device).float(), c64_750[sl].to(device).float(),
                        q32_750[sl].to(device).float(), ti,
                        torch.full((sl.stop - sl.start,), lam, device=device),
                        raw_stats, priors, noise=eps_750[sl].to(device).float(),
                    ).cpu().half())
                draft_cache[(lam, wrong)] = torch.cat(chunks, 0)

            ze_pool = draft_cache.get((lam, wrong))
            writer = RawWriterV29(full_tag, dec=dec, device=device)
            writer.path = OUT / "raw" / full_tag
            writer.path.mkdir(parents=True, exist_ok=True)
            kw_call = {k: v for k, v in kw.items() if k != "draft_lambda"}
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                if use_ecore_direct:
                    zo = ze_pool[sl].to(device).float()
                else:
                    ti = (
                        pick_wrong_cross_tid(sid_750[sl], tid_750[sl]).to(device)
                        if wrong else tid_750[sl].to(device)
                    )
                    u_st = match_cnx_k8_submode(cnx_gray_750[sl].to(device).float(), ti, cnx_bank)
                    ze = ze_pool[sl].to(device).float() if kw["tau0"] > 0.0 else None
                    zo = integrate_pcore_trajectory(
                        pcore, ze, eps_750[sl].to(device).float(),
                        y16_750[sl].to(device).float(), q32_750[sl].to(device).float(),
                        ti, u_st, steps=6, solver="dpm2m", **kw_call,
                    )
                writer.write_batch(zo, tasks[sl])
            writer.finalize(arm=full_tag, s=sv, wrong=wrong, schedule=kw)
            summary = run_measure_subprocess(OUT / "raw" / full_tag, m_dir, arm_name=full_tag, device=device)
            save_json(m_dir / "summary_v32.json", summary)

        s = read_json(m_dir / "summary_v32.json")
        c = s["cross600"]
        pt_s = {k[:3]: round(v["dino_s"], 3) for k, v in s.get("per_target_cross120", {}).items()}
        pt_c = {k[:3]: round(v["dino_c"], 3) for k, v in s.get("per_target_cross120", {}).items()}
        out[lvl_tag] = {
            "csd_top1": round(c["csd_top1"], 4),
            "dino_s": round(c["dino_s"], 4),
            "dino_c": round(c["dino_c"], 4),
            "clip_s": round(c["clip_s"], 4),
            "lpips": round(c["lpips"], 4),
            "same150_top1": round(s["same150"]["csd_top1"], 4),
            "same150_dino_c": round(s["same150"]["dino_c"], 4),
            "per_tgt_dino_s": pt_s,
            "per_tgt_dino_c": pt_c,
        }
        print(
            f"[V32 PCore] {full_tag:26s} | C={c['dino_c']:.4f} S={c['dino_s']:.4f} "
            f"Top1={c['csd_top1']*100:5.2f}% LP={c['lpips']:.4f} Same={s['same150']['csd_top1']*100:5.1f}% "
            f"| S_tgt:{pt_s}",
            flush=True,
        )

    del ecore, pcore, dec
    gc.collect()
    torch.cuda.empty_cache()
    return {"levels": out, "latency_4090": lat}


def train_pcore_nodino(
    ecore_ckpt: Path,
    arm_name: str = "PCore_NoDINO",
    *,
    updates: int = 3500,
    lr: float = 3.0e-4,
    batch_size: int = 128,
    smoke_steps: int = 0,
    device: str = "cuda",
) -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V32 + 200)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats(device)

    run_dir = OUT / "pcore" / arm_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = run_dir / f"{arm_name}_s{updates}.pt"
    rep_p = run_dir / "arm_report.json"
    if rep_p.exists() and ckpt_p.exists() and smoke_steps == 0:
        print(f"[{arm_name}] Reusing completed P-Core NoDINO report.", flush=True)
        return read_json(rep_p)

    assets = build_or_load_cnx_assets(device=device)
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    q32_all = stiefel["train"]["q32"]
    norm417_all = cnx_bank["norm_417_all"]
    sub_raw417 = cnx_bank["sub_raw417"]
    core_cls = [ci.cpu().long() for ci in cnx_bank["core_idx_per_style"]]

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    tr = v18["train"]
    w_luma = v18["luma_proj"]["w"].to(device).float()
    b_luma = v18["luma_proj"]["b"].to(device).float()

    z_all = tr["z"]
    sid_all = tr["sid"].long()
    y16_all = coarse_y16_lcn(tr["y_64"].float()).half()
    all_cls = [(sid_all == s).nonzero(as_tuple=True)[0] for s in range(5)]

    # Use Pool C structural targets (y_64, z_real, tid, real_idx) and strictly replace q32 with Zero-DINO q32_cnx[real_idx]!
    pool_c = torch.load(POOL_C_PATH, map_location="cpu", weights_only=False)
    pc_y16 = coarse_y16_lcn(pool_c["y_64"].float()).half()
    pc_zreal = pool_c["z_real"]
    pc_tid = pool_c["tid"].long()
    pc_ridx = pool_c["real_idx"].long()
    pc_q32 = q32_all[pc_ridx]

    swd_critic = _HighTEndpointSWDCritic(device=device)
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
        u_ex = norm417_all[idx_self].to(device, non_blocking=True).float()

        p_pick = torch.randint(0, len(pc_tid), (n_pc,))
        z1 = torch.cat([z1, pc_zreal[p_pick].to(device, non_blocking=True).float()], dim=0)
        tid = torch.cat([tid, pc_tid[p_pick].to(device, non_blocking=True)], dim=0)
        q32 = torch.cat([q32, pc_q32[p_pick].to(device, non_blocking=True).float()], dim=0)
        y16 = torch.cat([y16, pc_y16[p_pick].to(device, non_blocking=True).float()], dim=0)
        u_ex = torch.cat([u_ex, norm417_all[pc_ridx[p_pick]].to(device, non_blocking=True).float()], dim=0)

        sub_k = torch.randint(0, 8, (batch_size,))
        u_sub = sub_raw417[tid.cpu(), sub_k].to(device, non_blocking=True).float()
        u_in = torch.where(torch.rand(batch_size, 1, device=device) < 0.75, u_ex, u_sub)

        q32_aug = q32 + 0.06 * torch.randn_like(q32)
        q32_aug = q32_aug - q32_aug.mean(dim=(2, 3), keepdim=True)
        y16_aug, y16_clean_m = _blur_or_drop_y16(y16, drop_prob=0.40)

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
            phuber = _pseudo_huber_velocity(pred_v, target_v, delta=0.05)
            z1_hat = (zt + (1.0 - tau).view(batch_size, 1, 1, 1) * pred_v.float()).clamp(-5.5, 5.5)
            y16_hat = project_latent_y16_lcn(z1_hat, w_luma, b_luma)
            w_st = (tau > 0.25).float() * (~dc).float() * y16_clean_m.float() * (gamma_b > 0.75).float()
            st_loss = ((y16_hat - y16).abs().mean(dim=(1, 2, 3)) * w_st).sum() / w_st.sum().clamp_min(1.0)
            loss_main = phuber + 0.10 * st_loss
        loss_main.backward()

        pix_val = 0.0
        if step % 2 == 0:
            hi_idx = ((tau >= 0.60) & (tau <= 0.95) & (~dc)).nonzero().flatten()
            if len(hi_idx) >= 2:
                pick = hi_idx[:6]
                g_main = [p.grad.detach().clone() if p.grad is not None else None for p in params_list]
                norm_main = math.sqrt(sum(float(g.square().sum().item()) for g in g_main if g is not None))
                opt.zero_grad(set_to_none=True)

                pg_s = torch.Generator(device=device).manual_seed(SEED_V32 + 9000 + step)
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
            print(f"[{arm_name}] {step:4d}/{target_steps} phuber={float(phuber):.4f} st={float(st_loss):.4f} pix={pix_val:.4f} gn={float(gn):.2f} ({dt:.3f}s/st)", flush=True)

    vram_gb = assert_vram_budget(device=device, tag=arm_name)
    elapsed_min = round((time.monotonic() - t0) / 60.0, 2)
    del model, opt, swd_critic
    gc.collect()
    torch.cuda.empty_cache()

    if smoke_steps > 0:
        del ema
        torch.cuda.empty_cache()
        return {"arm": arm_name, "params": n_params, "peak_vram_gb": round(vram_gb, 3), "elapsed_min": elapsed_min}

    atomic_save({"ema": ema.state_dict(), "step": updates, "params": n_params, "use_gamma": True, "normalize_u": True, "use_pool_c": True, "use_swd": True, "nodino": True}, ckpt_p)
    del ema
    gc.collect()
    torch.cuda.empty_cache()

    eval_out = evaluate_pcore_nodino(ckpt_p, ecore_ckpt, tag=arm_name, device=device)
    rep = {
        "updated_utc": utc(),
        "arm": arm_name,
        "params": n_params,
        "train_min": elapsed_min,
        "peak_vram_gb": round(vram_gb, 3),
        "ckpt": str(ckpt_p),
        "ecore_ckpt": str(ecore_ckpt),
        **eval_out,
    }
    save_json(rep_p, rep)
    print(f"[{arm_name} DONE] train={elapsed_min}m vram={vram_gb:.2f}GB lat={eval_out['latency_4090']} -> {rep_p}", flush=True)
    return rep


def run_all_nodino(ecore_updates: int = 2800, pcore_updates: int = 3500, smoke: bool = False, device: str = "cuda") -> dict:
    assets = build_or_load_cnx_assets(device=device)
    ec_rep = train_ecore_nodino(updates=ecore_updates, smoke_steps=(6 if smoke else 0), device=device)
    ec_ckpt = OUT / "ecore/ECore_NoDINO/ECore_NoDINO_final.pt"
    if smoke:
        pc_rep = train_pcore_nodino(ec_ckpt, updates=pcore_updates, smoke_steps=6, device=device)
        return {"assets_params": assets["stiefel"]["cnx_stage3_params"], "ecore_smoke": ec_rep, "pcore_smoke": pc_rep}

    pc_rep = train_pcore_nodino(ec_ckpt, updates=pcore_updates, smoke_steps=0, device=device)
    summary = {
        "updated_utc": utc(),
        "cnx_stage3_params": assets["stiefel"]["cnx_stage3_params"],
        "cnx_stage3_latency_4090": assets["stiefel"]["latency_4090"],
        "gram_leak_audit": assets["stiefel"]["gram_leak_audit"],
        "ecore_params": ec_rep["params"],
        "pcore_params": pc_rep["params"],
        "ecore": ec_rep,
        "pcore": pc_rep,
    }
    save_json(OUT / "v32_nodino_summary.json", summary)
    print(f"[V32 FULL ZERO-DINO DONE] -> {OUT / 'v32_nodino_summary.json'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & Eval Complete Zero-DINO E-Core + P-Core Suite")
    ap.add_argument("--ecore-updates", type=int, default=2800)
    ap.add_argument("--pcore-updates", type=int, default=3500)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_all_nodino(ecore_updates=args.ecore_updates, pcore_updates=args.pcore_updates, smoke=args.smoke, device=args.device)


if __name__ == "__main__":
    main()
