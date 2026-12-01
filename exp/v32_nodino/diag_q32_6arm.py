"""Step 1 (~8 min on 4090): Q32 6-Arm Causal Diagnosis on existing PStar_seed0.
Matrix: tau0 in {0.75 (s=0.85), 0.00 (s=1.50)} x Q32 in {correct, zero, shuffled}.
"""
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
from exp.v29_biglittle import RawWriterV29, atomic_save
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase2_tune import default_knob_schedule, integrate_pcore_trajectory
from exp.v32_nodino import ECORE_CKPT, OUT, SEED_V32, V29_PCORE_CKPT
from src.eval.metrics import paired_cluster_ci
from src.eval.runner import run_measure_subprocess
from src.utils import load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import read_json, sanitize_cuda_env, save_json, seed_all, utc


def perturb_q32(q32: torch.Tensor, mode: str, seed: int = SEED_V32) -> torch.Tensor:
    """Apply exact Q32 condition: 'correct', 'zero', or spatially 'shuffled'."""
    if mode == "correct":
        return q32
    if mode == "zero":
        return torch.zeros_like(q32)
    if mode == "shuffled":
        B, C, H, W = q32.shape
        gen = torch.Generator(device=q32.device).manual_seed(seed)
        flat = q32.flatten(2)  # (B, C, H*W)
        out = torch.empty_like(flat)
        for i in range(B):
            perm = torch.randperm(H * W, device=q32.device, generator=gen)
            out[i] = flat[i, :, perm]
        return out.view(B, C, H, W)
    raise ValueError(f"Unknown q32 mode: {mode!r}")


@torch.no_grad()
def run_q32_6arm_diag(pcore_ckpt: Path = V29_PCORE_CKPT, device: str = "cuda") -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V32)
    t0 = time.monotonic()

    ec_sv = torch.load(ECORE_CKPT, map_location="cpu", weights_only=False)
    raw_stats = ec_sv["raw_stats"].to(device)
    priors = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)

    pc_sv = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(
        base_dim=144, u_dim=417, cond_dim=320,
        use_gamma=bool(pc_sv.get("use_gamma", True)),
        normalize_u=bool(pc_sv.get("normalize_u", True)),
    ).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_sv["ema"], strict=True)

    raw_bank = build_or_load_raw_k8_bank(device=device)
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    c21 = load_cache("runs/v21/cache/v21_stiefel_ref_cache.pt")
    dec = load_s10_decoder(device)

    tasks, z_src, _ = tasks_and_sources()
    tid_750 = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    y16_750 = project_latent_y16_lcn(z_src.float(), v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    d16_750 = ts["dino_16"].float()
    c64_750 = ts["c_64"].float()
    q32_750 = c21["test750"]["q32"].float()
    eps_750 = torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED))

    # Precompute E-Core draft for tau0=0.75 (s=0.85 -> draft_lambda=0.75)
    ze_l75_chunks = []
    lam75 = 0.75
    for st in range(0, len(tasks), 32):
        sl = slice(st, min(st + 32, len(tasks)))
        ze_l75_chunks.append(ecore(
            z_src[sl].to(device).float(), c64_750[sl].to(device).float(), q32_750[sl].to(device).float(),
            tid_750[sl].to(device), torch.full((sl.stop - sl.start,), lam75, device=device),
            raw_stats, priors, noise=eps_750[sl].to(device).float(),
        ).cpu().half())
    ze_l75 = torch.cat(ze_l75_chunks, 0)

    configs = [
        ("tau075", 0.85, ze_l75),  # tau0=0.7500
        ("tau000", 1.50, None),    # tau0=0.0000
    ]
    results = {}
    for t_tag, s_val, ze_pool in configs:
        kw = default_knob_schedule(s_val, use_gamma=True)
        kw_call = {k: v for k, v in kw.items() if k != "draft_lambda"}
        for q_mode in ("correct", "zero", "shuffled"):
            arm_tag = f"q32diag_{t_tag}_{q_mode}"
            m_dir = OUT / "measured" / arm_tag
            if not (m_dir / "summary_v32.json").exists():
                writer = RawWriterV29(arm_tag, dec=dec, device=device)
                writer.path = OUT / "raw" / arm_tag
                writer.path.mkdir(parents=True, exist_ok=True)
                for st in range(0, len(tasks), 32):
                    sl = slice(st, min(st + 32, len(tasks)))
                    ti = tid_750[sl].to(device)
                    u_st = match_raw_k8_submode(d16_750[sl].to(device).float(), ti, raw_bank)
                    q_in = perturb_q32(q32_750[sl].to(device).float(), q_mode, seed=SEED_V32 + st)
                    ze = ze_pool[sl].to(device).float() if ze_pool is not None else None
                    zo = integrate_pcore_trajectory(
                        pcore, ze, eps_750[sl].to(device).float(),
                        y16_750[sl].to(device).float(), q_in, ti, u_st,
                        steps=6, solver="dpm2m", **kw_call,
                    )
                    writer.write_batch(zo, tasks[sl])
                writer.finalize(arm=arm_tag, s=s_val, q_mode=q_mode, schedule=kw)
                summary = run_measure_subprocess(OUT / "raw" / arm_tag, m_dir, arm_name=arm_tag, device=device)
                save_json(m_dir / "summary_v32.json", summary)

            summary = read_json(m_dir / "summary_v32.json")
            c = summary["cross600"]
            pt_s = {k[:3]: round(v["dino_s"], 3) for k, v in summary.get("per_target_cross120", {}).items()}
            results[arm_tag] = {
                "tau0": kw["tau0"],
                "q_mode": q_mode,
                "dino_c": round(c["dino_c"], 4),
                "dino_s": round(c["dino_s"], 4),
                "csd_top1": round(c["csd_top1"], 4),
                "clip_s": round(c["clip_s"], 4),
                "lpips": round(c["lpips"], 4),
                "same150_top1": round(summary["same150"]["csd_top1"], 4),
                "same150_dino_c": round(summary["same150"]["dino_c"], 4),
                "per_tgt_dino_s": pt_s,
            }
            print(
                f"[Q32 DIAG] {arm_tag:24s} | C={c['dino_c']:.4f} S={c['dino_s']:.4f} "
                f"Top1={c['csd_top1']*100:5.2f}% LP={c['lpips']:.4f} SameC={summary['same150']['dino_c']:.4f} "
                f"| S_tgt:{pt_s}",
                flush=True,
            )

    ci = {}
    for t_tag, _, _ in configs:
        r_corr = read_json(OUT / f"measured/q32diag_{t_tag}_correct/eval.json")["rows"]
        for bad in ("zero", "shuffled"):
            r_bad = read_json(OUT / f"measured/q32diag_{t_tag}_{bad}/eval.json")["rows"]
            ci[f"{t_tag}_correct_minus_{bad}"] = paired_cluster_ci(r_corr, r_bad)

    payload = {
        "updated_utc": utc(),
        "pcore_ckpt": str(pcore_ckpt),
        "wall_sec": round(time.monotonic() - t0, 2),
        "results": results,
        "paired_ci": ci,
    }
    save_json(OUT / "q32_6arm_diag.json", payload)
    print(f"[Q32 6-ARM DIAG DONE] in {payload['wall_sec']:.1f}s -> {OUT / 'q32_6arm_diag.json'}", flush=True)
    del ecore, pcore, dec
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Run V32 6-Arm Q32 Causal Diagnosis on PStar_seed0")
    ap.add_argument("--ckpt", type=Path, default=V29_PCORE_CKPT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_q32_6arm_diag(pcore_ckpt=args.ckpt, device=args.device)


if __name__ == "__main__":
    main()
