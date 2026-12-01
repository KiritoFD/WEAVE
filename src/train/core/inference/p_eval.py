"""Full test750 evaluation for trained V34 P-Core checkpoints."""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch

from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v27_single.bare_q32 import load_cache
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v33_semantic_control.assets import build_or_load_q64_hi32_cache
from src.model.conditioning import integrate_v33_trajectory, match_cnx_k8_submode
from src.model.student import build_student_model
from src.train.core.inference.p_style import build_or_load_style_instances
from src.train.core.inference.p_model import load_pcore_from_v34_ckpt, retrieve_continuous_style_u
from src.train.core.support.analytic import (build_or_load_analytic_priors,
    reconstruct_analytic_draft)
from src.train.core.support.p_schedule import schedule_for_v34
from src.utils import load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import sanitize_cuda_env
from exp.v34_frontier import OUT, V32_ECORE_CKPT, RawWriterV34, measure_and_summarize_v34

@torch.no_grad()
def evaluate_v34_arm(
    arm_name: str,
    ckpt_path: Path,
    *,
    knob_list: tuple[float, ...] = (0.75, 0.85, 1.00, 1.25, 1.50),
    include_tau0: bool = False,
    eval_wrong: bool = True,
    analytic_mode: str = "A0",
    output_root: Path | None = None,
    device: str = "cuda",
    convnext_path: Path | None = None,
    vgg16_path: Path | None = None,
    s10_path: Path | None = None,
    ecore_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Evaluate a V34 checkpoint on full test750 via S10 + process-isolated referee."""
    sanitize_cuda_env()
    eval_root = output_root or OUT
    model, cfg = load_pcore_from_v34_ckpt(ckpt_path, device=device)
    style_mode = str(cfg.get("style_mode", "k8"))
    use_adapter = bool(cfg.get("use_adapter", False))

    assets = build_or_load_cnx_assets(device=device)
    stiefel, cnx_bank = assets["stiefel"], assets["bank"]
    q16_750 = stiefel["test750"]["q32"].float()
    cnx_gray_750 = stiefel["test750"]["cnx_gray"].float()
    inst_cache = (build_or_load_style_instances(device=device, convnext_path=convnext_path,
                                                s10_path=s10_path)
                  if style_mode != "k8" else None)
    q32_hi_750 = build_or_load_q64_hi32_cache(device=device)["test750"]["q32_hi"].float() if use_adapter else None

    ec_sv = torch.load(ecore_checkpoint or V32_ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_sv["raw_stats"].to(device)
    priors_ec = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)
    priors_a = build_or_load_analytic_priors(priors_ec) if analytic_mode != "A0" else None

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    dec = load_s10_decoder(device, checkpoint_path=s10_path)

    tasks, z_src, _ = tasks_and_sources()
    sid_750 = torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long)
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    c64_750 = ts["c_64"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    eval_specs: list[tuple[str, dict[str, Any], bool]] = []
    for kv in knob_list:
        kw = schedule_for_v34(kv)
        lbl = f"s{int(round(kv * 100)):03d}"
        eval_specs.append((lbl, kw, False))
    if include_tau0:
        eval_specs.append(("tau0", {"tau0": 0.0, "ws": 4.5, "wc": 1.8, "wsp": 1.35, "rescale_phi": 0.40, "gamma": 0.35, "lscale": 0.72, "draft_lambda": 0.75}, False))
    if eval_wrong:
        eval_specs.append(("s085_wrong", schedule_for_v34(0.85), True))

    draft_cache: dict[tuple[float, bool], torch.Tensor] = {}
    levels: dict[str, Any] = {}

    for lvl_tag, kw, wrong in eval_specs:
        full_tag = f"{arm_name}_{lvl_tag}"
        m_dir = eval_root / "measured" / full_tag
        if not (m_dir / "summary_v34.json").exists():
            t0_v = float(kw["tau0"])
            lam = round(float(kw.get("draft_lambda", 0.75)), 3)
            if t0_v > 0.0 and (lam, wrong) not in draft_cache:
                chunks = []
                for st in range(0, len(tasks), 32):
                    sl = slice(st, min(st + 32, len(tasks)))
                    ti = pick_wrong_cross_tid(sid_750[sl], tid_750[sl]).to(device) if wrong else tid_750[sl].to(device)
                    ze = ecore(
                        z_src[sl].to(device).float(), c64_750[sl].to(device).float(),
                        q16_750[sl].to(device).float(), ti,
                        torch.full((sl.stop - sl.start,), lam, device=device),
                        raw_stats, priors_ec, noise=eps_750[sl].to(device).float(),
                    )
                    if priors_a is not None:
                        ze = reconstruct_analytic_draft(ze, ti, priors_a, mode=analytic_mode)
                    chunks.append(ze.cpu().half())
                draft_cache[(lam, wrong)] = torch.cat(chunks, 0)
            ze_pool = draft_cache.get((lam, wrong))

            writer = RawWriterV34(full_tag, dec=dec, device=device, raw_root=eval_root / "raw",
                                  s10_path=s10_path)
            kw_call = {k: v for k, v in kw.items() if k != "draft_lambda"}
            for st in range(0, len(tasks), 32):
                sl = slice(st, min(st + 32, len(tasks)))
                ti = pick_wrong_cross_tid(sid_750[sl], tid_750[sl]).to(device) if wrong else tid_750[sl].to(device)
                if style_mode == "k8":
                    u_st = match_cnx_k8_submode(cnx_gray_750[sl].to(device).float(), ti, cnx_bank)
                else:
                    assert inst_cache is not None
                    u_st = retrieve_continuous_style_u(cnx_gray_750[sl].to(device).float(), ti, inst_cache, cond_key=style_mode)
                ze = ze_pool[sl].to(device).float() if t0_v > 0.0 else None
                qh = q32_hi_750[sl].to(device).float() if q32_hi_750 is not None else None
                zo = integrate_v33_trajectory(
                    model, ze, eps_750[sl].to(device).float(),
                    y16_750[sl].to(device).float(), q16_750[sl].to(device).float(),
                    ti, u_st, steps=6, solver="dpm2m", q32_hi=qh, **kw_call,
                )
                writer.write_batch(zo, tasks[sl])
            writer.finalize(arm=full_tag, wrong=wrong, schedule=kw, analytic_mode=analytic_mode)

        res = measure_and_summarize_v34(full_tag, device=device, output_root=eval_root)
        levels[lvl_tag] = res
        print(
            f"[V34 Eval] {full_tag:28s} | C={res['dino_c']:.4f} S={res['dino_s']:.4f} "
            f"Top5={res['dino_s_top5']:.4f} CSLS={res['csls_k10']:.4f} "
            f"Top1={res['csd_top1']*100:5.2f}% LP={res['lpips']:.4f} Same={res['same150_top1']*100:5.1f}%",
            flush=True,
        )

    del model, ecore, dec
    gc.collect()
    torch.cuda.empty_cache()
    return levels
