"""Evaluate trained Shan-shui E-Core & P-Core on held-out test photos and held-out paintings."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from exp.v32_nodino.cnx_layout import match_cnx_k8_submode
from exp.v33_semantic_control.models import integrate_v33_trajectory
from exp.v35_final import build_pcore_startpoint
from exp.v35_final.common import load_pcore_v35, make_v35_schedule
from src.model.student import build_student_model
from src.shanshui import load_rgb512, make_comparison_grid, resolve_repo_path
from src.utils import FeatureStack, decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import sanitize_cuda_env, seed_all


@torch.no_grad()
def evaluate_shanshui(
    cfg: dict[str, Any],
    cache_path: Path,
    pcore_ckpt: Path,
    ecore_ckpt: Path,
    *,
    force: bool = False,
) -> Path:
    """Evaluate E-only, E->A3->P, and P-only vs frozen C2 on all held-out test photos."""
    out_dir = resolve_repo_path(cfg["output_dir"]) / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "eval_summary.json"
    if summary_path.is_file() and not force:
        print(f"[Eval] Reusing {summary_path}", flush=True)
        return summary_path

    sanitize_cuda_env()
    seed_all(EVAL_SEED)
    device = str(cfg.get("device", "cuda:0"))
    t0 = time.monotonic()

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    te = cache["test_photo"]
    photo_paths = [Path(p) for p in cache["paths"]["test_photos"]]
    ho_paint_paths = [Path(p) for p in cache["paths"]["test_paintings"]]
    tid_slot = int(cache["tid_slot"])
    a3_priors = {k: v.to(device).float() for k, v in cache["a3_priors"].items()}
    sh_bank = {k: v.to(device) for k, v in cache["shanshui_bank"].items()}

    n_te = len(te["z"])
    eps = torch.randn((n_te, 4, 64, 64), generator=torch.Generator().manual_seed(EVAL_SEED))
    tid_b = torch.full((n_te,), tid_slot, dtype=torch.long)

    # Load trained Shan-shui E-Core & P-Core + frozen C2 baseline
    ec_ck = torch.load(ecore_ckpt, map_location="cpu", weights_only=False)
    raw_stats = ec_ck["raw_stats"].to(device).float()
    ec_priors = {k: v.to(device).float() for k, v in ec_ck["priors"].items()}
    ecore = build_student_model("unet", raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_ck["ema"], strict=True)

    pcore_sh, _ = load_pcore_v35(pcore_ckpt, device=device)
    base_ckpt = cfg["p"].get("baseline_ckpt") or cfg["p"].get("warmstart_ckpt")
    pcore_c2, _ = load_pcore_v35(resolve_repo_path(base_ckpt), device=device)

    gen_z: dict[str, torch.Tensor] = {}

    def _run_e(lam: float) -> torch.Tensor:
        outs = []
        for s in range(0, n_te, 16):
            sl = slice(s, min(n_te, s + 16))
            ze = ecore(
                te["z"][sl].to(device).float(),
                te["c64"][sl].to(device).float(),
                te["q32"][sl].to(device).float(),
                tid_b[sl].to(device),
                torch.full((sl.stop - sl.start,), lam, device=device),
                raw_stats,
                ec_priors,
                noise=eps[sl].to(device),
            )
            outs.append(ze.cpu())
        return torch.cat(outs, 0)

    def _run_ep(p_net, sv: float, *, use_e: bool = True, tau0_override: float | None = None) -> torch.Tensor:
        kw = make_v35_schedule(sv, ws_mul=1.0, wc_mul=1.2, dtau0=-0.05)
        lam_d = float(kw.pop("draft_lambda", 0.75))
        if tau0_override is not None:
            kw["tau0"] = tau0_override
        outs = []
        for s in range(0, n_te, 16):
            sl = slice(s, min(n_te, s + 16))
            zb = te["z"][sl].to(device).float()
            tb = tid_b[sl].to(device)
            if use_e:
                zd = ecore(zb, te["c64"][sl].to(device).float(), te["q32"][sl].to(device).float(), tb,
                           torch.full((len(zb),), lam_d, device=device), raw_stats, ec_priors, noise=eps[sl].to(device))
            else:
                zd = zb
            zs = build_pcore_startpoint(zd, tb, a3_priors, alpha_y=1.0, alpha_c=1.0)
            u_st = match_cnx_k8_submode(te["cg"][sl].to(device).float(), tb, sh_bank)
            zo = integrate_v33_trajectory(
                p_net, zs, eps[sl].to(device), te["y16"][sl].to(device).float(),
                te["q32"][sl].to(device).float(), tb, u_st, steps=6, solver="dpm2m", **kw,
            )
            outs.append(zo.cpu())
        return torch.cat(outs, 0)

    for lam in (0.50, 0.75, 1.00):
        gen_z[f"Shanshui_E_l{int(round(lam * 100)):03d}"] = _run_e(lam)
    for sv in (0.65, 0.85, 1.00, 1.25):
        gen_z[f"Shanshui_EP_s{int(round(sv * 100)):03d}"] = _run_ep(pcore_sh, sv, use_e=True)
    gen_z["Shanshui_P_only_s085"] = _run_ep(pcore_sh, 0.85, use_e=False, tau0_override=0.55)
    gen_z["C2_Frozen_P_only_t55"] = _run_ep(pcore_c2, 0.85, use_e=False, tau0_override=0.55)

    del ecore, pcore_sh, pcore_c2
    gc.collect()
    torch.cuda.empty_cache()

    s10 = load_s10_decoder(device)
    gen_rgb = {k: decode_s10(s10, zv.to(device), batch=8, output_cpu=True).clamp(0.0, 1.0) for k, zv in gen_z.items()}
    del s10
    gc.collect()
    torch.cuda.empty_cache()

    # Load test photos and held-out paintings for FeatureStack scoring
    crop_ar = bool(cfg.get("clean_filter", {}).get("crop_extreme_ar", False))
    photo_rgb = torch.stack([load_rgb512(p, crop_extreme_ar=crop_ar) for p in photo_paths], 0)
    ho_rgb = torch.stack([load_rgb512(p, crop_extreme_ar=crop_ar) for p in ho_paint_paths], 0)

    stack = FeatureStack(device)
    f_src = stack.extract([Image.fromarray((x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)) for x in photo_rgb], batch=16)
    f_ho = stack.extract([Image.fromarray((x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)) for x in ho_rgb], batch=16)
    ho_dino = f_ho["dino"].to(device)
    ho_clip_proto = F.normalize(f_ho["clip"].mean(dim=0, keepdim=True), dim=-1).to(device)

    metrics = {}
    for arm, out_rgb in gen_rgb.items():
        u8 = (out_rgb * 255.0).round().to(torch.uint8)
        fo = stack.extract([Image.fromarray(x.permute(1, 2, 0).numpy()) for x in u8], batch=16)
        lp = stack.lpips_vs(u8, photo_rgb, batch=8).cpu()
        dino_c = (fo["dino"] * f_src["dino"]).sum(dim=-1).cpu()
        dino_s = (fo["dino"].to(device) @ ho_dino.T).max(dim=-1).values.cpu()
        clip_s = (fo["clip"].to(device) @ ho_clip_proto.T).squeeze(-1).cpu()
        metrics[arm] = {
            "n_photos": n_te,
            "n_heldout_refs": len(ho_paint_paths),
            "dino_c": round(float(dino_c.mean()), 4),
            "dino_s_heldout_max": round(float(dino_s.mean()), 4),
            "clip_s_heldout": round(float(clip_s.mean()), 4),
            "lpips_vs_photo": round(float(lp.mean()), 4),
        }
        print(f"  [Eval {arm}] {metrics[arm]}", flush=True)

    # Save showcase comparison grid for first 6 photos
    arm_cols = [
        "C2_Frozen_P_only_t55",
        "Shanshui_E_l075",
        "Shanshui_E_l100",
        "Shanshui_EP_s065",
        "Shanshui_EP_s085",
        "Shanshui_EP_s100",
        "Shanshui_EP_s125",
    ]
    rows = []
    for i in range(min(6, n_te)):
        r = [(photo_rgb[i].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)]
        for arm in arm_cols:
            r.append((gen_rgb[arm][i].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8))
        rows.append(r)
    make_comparison_grid(rows, ["Photo"] + arm_cols, [p.stem for p in photo_paths[:6]], cell=512).save(out_dir / "showcase_grid.png")

    del stack
    gc.collect()
    torch.cuda.empty_cache()

    summary = {"eval_sec": round(time.monotonic() - t0, 2), "metrics": metrics}
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Eval] Done in {summary['eval_sec']}s -> {summary_path}", flush=True)
    return summary_path
