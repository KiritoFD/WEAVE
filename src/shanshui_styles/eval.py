"""Evaluate Photo->3-Substyles (ink_wash, light_crimson, blue_green) models without cross-painting transfer."""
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
from src.shanshui_styles import (
    STYLES,
    STYLE_ZH,
    load_rgb512,
    make_comparison_grid,
    resolve_repo_path,
    validate_substyle_config,
)
from src.utils import FeatureStack, decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import sanitize_cuda_env, seed_all


@torch.no_grad()
def evaluate_substyles(
    cfg: dict[str, Any],
    cache_path: Path,
    pcore_ckpt: Path,
    ecore_ckpt: Path,
    *,
    force: bool = False,
) -> Path:
    """Evaluate all 150 test photos x 3 target sub-styles (450 tasks) with 3-way style separation metrics."""
    validate_substyle_config(cfg)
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
    ho_by_style = {k: [Path(p) for p in v] for k, v in cache["paths"]["test_paintings_by_style"].items()}
    a3_priors = {k: v.to(device).float() for k, v in cache["a3_priors"].items()}
    sh_bank = {k: v.to(device) for k, v in cache["shanshui_bank"].items()}

    n_te = len(te["z"])
    eps = torch.randn((n_te, 4, 64, 64), generator=torch.Generator().manual_seed(EVAL_SEED))

    ec_ck = torch.load(ecore_ckpt, map_location="cpu", weights_only=False)
    raw_stats = ec_ck["raw_stats"].to(device).float()
    ec_priors = {k: v.to(device).float() for k, v in ec_ck["priors"].items()}
    ecore = build_student_model("unet", raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_ck["ema"], strict=True)
    pcore, _ = load_pcore_v35(pcore_ckpt, device=device)

    gen_z: dict[tuple[str, int], torch.Tensor] = {}

    def _run_e(lam: float, tid_val: int) -> torch.Tensor:
        tb_all = torch.full((n_te,), tid_val, dtype=torch.long)
        outs = []
        for s in range(0, n_te, 16):
            sl = slice(s, min(n_te, s + 16))
            ze = ecore(
                te["z"][sl].to(device).float(),
                te["c64"][sl].to(device).float(),
                te["q32"][sl].to(device).float(),
                tb_all[sl].to(device),
                torch.full((sl.stop - sl.start,), lam, device=device),
                raw_stats,
                ec_priors,
                noise=eps[sl].to(device),
            )
            outs.append(ze.cpu())
        return torch.cat(outs, 0)

    def _run_ep(sv: float, tid_val: int, *, use_e: bool = True, tau0_override: float | None = None) -> torch.Tensor:
        kw = make_v35_schedule(sv, ws_mul=1.0, wc_mul=1.2, dtau0=-0.05)
        lam_d = float(kw.pop("draft_lambda", 0.75))
        if tau0_override is not None:
            kw["tau0"] = tau0_override
        tb_all = torch.full((n_te,), tid_val, dtype=torch.long)
        outs = []
        for s in range(0, n_te, 16):
            sl = slice(s, min(n_te, s + 16))
            zb = te["z"][sl].to(device).float()
            tb = tb_all[sl].to(device)
            if use_e:
                zd = ecore(zb, te["c64"][sl].to(device).float(), te["q32"][sl].to(device).float(), tb,
                           torch.full((len(zb),), lam_d, device=device), raw_stats, ec_priors, noise=eps[sl].to(device))
            else:
                zd = zb
            zs = build_pcore_startpoint(zd, tb, a3_priors, alpha_y=1.0, alpha_c=1.0)
            u_st = match_cnx_k8_submode(te["cg"][sl].to(device).float(), tb, sh_bank)
            zo = integrate_v33_trajectory(
                pcore, zs, eps[sl].to(device), te["y16"][sl].to(device).float(),
                te["q32"][sl].to(device).float(), tb, u_st, steps=6, solver="dpm2m", **kw,
            )
            outs.append(zo.cpu())
        return torch.cat(outs, 0)

    arms = ["E_l075", "EP_s065", "EP_s085", "EP_s100", "P_only_s085"]
    for tid_val in range(len(STYLES)):
        gen_z[("E_l075", tid_val)] = _run_e(0.75, tid_val)
        gen_z[("EP_s065", tid_val)] = _run_ep(0.65, tid_val, use_e=True)
        gen_z[("EP_s085", tid_val)] = _run_ep(0.85, tid_val, use_e=True)
        gen_z[("EP_s100", tid_val)] = _run_ep(1.00, tid_val, use_e=True)
        gen_z[("P_only_s085", tid_val)] = _run_ep(0.85, tid_val, use_e=False, tau0_override=0.55)

    del ecore, pcore
    gc.collect()
    torch.cuda.empty_cache()

    s10 = load_s10_decoder(device)
    gen_rgb = {k: decode_s10(s10, zv.to(device), batch=8, output_cpu=True).clamp(0.0, 1.0) for k, zv in gen_z.items()}
    del s10
    gc.collect()
    torch.cuda.empty_cache()

    crop_ar = bool(cfg.get("crop_extreme_ar", True))
    photo_rgb = torch.stack([load_rgb512(p, crop_extreme_ar=crop_ar) for p in photo_paths], 0)
    stack = FeatureStack(device)
    f_src = stack.extract([Image.fromarray((x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)) for x in photo_rgb], batch=16)

    ho_dino_protos, ho_clip_protos, ho_dino_all = [], [], []
    for style in STYLES:
        rgb_s = torch.stack([load_rgb512(p, crop_extreme_ar=crop_ar) for p in ho_by_style[style]], 0)
        f_s = stack.extract([Image.fromarray((x.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)) for x in rgb_s], batch=16)
        ho_dino_all.append(f_s["dino"].to(device))
        ho_dino_protos.append(F.normalize(f_s["dino"].mean(dim=0, keepdim=True), dim=-1).to(device))
        ho_clip_protos.append(F.normalize(f_s["clip"].mean(dim=0, keepdim=True), dim=-1).to(device))
    dino_proto_mat = torch.cat(ho_dino_protos, 0)  # (3, D)
    clip_proto_mat = torch.cat(ho_clip_protos, 0)  # (3, D)

    results: dict[str, Any] = {}
    for arm in arms:
        per_style: dict[str, Any] = {}
        all_dc, all_ds, all_cs, all_lp, all_t1d, all_t1c, all_mg = [], [], [], [], [], [], []
        for tid_val, style in enumerate(STYLES):
            out_rgb = gen_rgb[(arm, tid_val)]
            u8 = (out_rgb * 255.0).round().to(torch.uint8)
            fo = stack.extract([Image.fromarray(x.permute(1, 2, 0).numpy()) for x in u8], batch=16)
            lp = stack.lpips_vs(u8, photo_rgb, batch=8).cpu()
            dc = (fo["dino"] * f_src["dino"]).sum(dim=-1).cpu()
            ds_max = (fo["dino"].to(device) @ ho_dino_all[tid_val].T).max(dim=-1).values.cpu()
            cs_tgt = (fo["clip"].to(device) @ clip_proto_mat[tid_val : tid_val + 1].T).squeeze(-1).cpu()

            dino_sims = (fo["dino"].to(device) @ dino_proto_mat.T).cpu()  # (N, 3)
            clip_sims = (fo["clip"].to(device) @ clip_proto_mat.T).cpu()  # (N, 3)
            top1_dino = (dino_sims.argmax(dim=-1) == tid_val).float()
            top1_clip = (clip_sims.argmax(dim=-1) == tid_val).float()
            other_idx = [j for j in range(len(STYLES)) if j != tid_val]
            margin_dino = dino_sims[:, tid_val] - dino_sims[:, other_idx].max(dim=-1).values

            per_style[style] = {
                "n_photos": n_te,
                "n_heldout_refs": len(ho_by_style[style]),
                "dino_c": round(float(dc.mean()), 4),
                "dino_s_heldout_max": round(float(ds_max.mean()), 4),
                "clip_s_heldout": round(float(cs_tgt.mean()), 4),
                "lpips_vs_photo": round(float(lp.mean()), 4),
                "style_top1_dino": round(float(top1_dino.mean()), 4),
                "style_top1_clip": round(float(top1_clip.mean()), 4),
                "style_margin_dino": round(float(margin_dino.mean()), 4),
            }
            all_dc.append(dc)
            all_ds.append(ds_max)
            all_cs.append(cs_tgt)
            all_lp.append(lp)
            all_t1d.append(top1_dino)
            all_t1c.append(top1_clip)
            all_mg.append(margin_dino)

        results[arm] = {
            "overall_450": {
                "n_tasks": n_te * len(STYLES),
                "dino_c": round(float(torch.cat(all_dc).mean()), 4),
                "dino_s_heldout_max": round(float(torch.cat(all_ds).mean()), 4),
                "clip_s_heldout": round(float(torch.cat(all_cs).mean()), 4),
                "lpips_vs_photo": round(float(torch.cat(all_lp).mean()), 4),
                "style_top1_dino": round(float(torch.cat(all_t1d).mean()), 4),
                "style_top1_clip": round(float(torch.cat(all_t1c).mean()), 4),
                "style_margin_dino": round(float(torch.cat(all_mg).mean()), 4),
            },
            "by_style": per_style,
        }
        print(f"  [Eval {arm}] overall={results[arm]['overall_450']}", flush=True)

    # Save showcase comparison grid: Photo | ink_wash | light_crimson | blue_green (using EP_s085)
    def _u8(t3: torch.Tensor) -> np.ndarray:
        return (t3.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)

    n_show = min(8, n_te)
    rows_imgs = [
        [_u8(photo_rgb[i])] + [_u8(gen_rgb[("EP_s085", t)][i]) for t in range(len(STYLES))]
        for i in range(n_show)
    ]
    col_titles = ["Photo"] + [f"{s} ({STYLE_ZH[s]})" for s in STYLES]
    row_titles = [photo_paths[i].stem for i in range(n_show)]
    make_comparison_grid(rows_imgs, col_titles, row_titles, cell=256).save(out_dir / "showcase_3styles.png")

    payload = {"eval_sec": round(time.monotonic() - t0, 2), "styles": list(STYLES), "arms": results}
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Eval] Done in {payload['eval_sec']:.2f}s -> {summary_path}", flush=True)
    return summary_path
