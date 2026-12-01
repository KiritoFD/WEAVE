"""V32 Zero-DINO Closing Calibration & Audit (Zero Retraining, ~12-15 min on 4090):
1. Action 1: Calibrate mid-range P-Core knots (s in [0.75, 1.00]) so s=0.85 hits DINO-C >= 0.612 & CSD Top-1 >= 66%.
2. Action 2: Audit s=1.50 Rococo K=8 ConvNeXt 4x4 routing distribution vs legacy DINO routing on the 120 Rococo cross tasks.
3. Action 3: Compute full metrics (DINO-S Max, Top-5 Mean, CSLS k=10, CSD Top-1, DINO-C, CLIP-S, LPIPS, Same150)
   and true cold-start RGB->RGB end-to-end latency on 4090 (including SD-VAE Encoder + ConvNeXt-Tiny Stage-3).
"""
from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import exp.v29_biglittle as v29_pkg
from exp.v18 import tasks_and_sources
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v25.r14_e2e_benchmark import load_a0_encoder
from exp.v27_single.bare_q32 import load_cache
from exp.v28_unified.student_models import build_student_model
from exp.v29_biglittle import RawWriterV29, compute_csls_k10, compute_dino_top5_mean
from exp.v29_biglittle.pcore_model import PCoreSLFUNet, match_raw_k8_submode
from exp.v29_biglittle.phase0_scout import build_or_load_raw_k8_bank
from exp.v29_biglittle.phase2_tune import default_knob_schedule, integrate_pcore_trajectory
from exp.v32_nodino import OUT, SEED_V32
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor, extract_cnx_q32, match_cnx_k8_submode
from src.eval.runner import run_measure_subprocess
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED, pick_wrong_cross_tid
from src.utils.runtime import REPO as ROOT, read_json, sanitize_cuda_env, save_json, seed_all, utc
from src.utils.structure import rgb_to_structure_64


def _to_float(val, key_hint: str = "") -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        if key_hint and key_hint in val and isinstance(val[key_hint], (int, float)):
            return float(val[key_hint])
        for k in ("cross600", "mean", "value", "top5_mean", "csls_k10"):
            if k in val and isinstance(val[k], (int, float)):
                return float(val[k])
    raise TypeError(f"Cannot coerce {type(val)} to float: {val}")


def _enrich_arm_metrics(arm_name: str) -> dict:
    """Read summary_v32.json and augment with DINO-S Top-5 Mean & CSLS k=10."""
    m_dir = OUT / "measured" / arm_name
    s_path = m_dir / "summary_v32.json"
    if not s_path.exists():
        raise FileNotFoundError(f"Missing {s_path}")
    s = read_json(s_path)
    old_out = v29_pkg.OUT
    v29_pkg.OUT = OUT
    try:
        csls = _to_float(compute_csls_k10(arm_name), "csls_k10")
        top5 = _to_float(compute_dino_top5_mean(m_dir), "dino_s_top5_mean")
    finally:
        v29_pkg.OUT = old_out

    c = s["cross600"]
    sm = s["same150"]
    return {
        "arm": arm_name,
        "dino_c": round(float(c["dino_c"]), 4),
        "dino_s": round(float(c["dino_s"]), 4),
        "dino_s_top5": round(top5, 4),
        "csls_k10": round(csls, 4),
        "csd_top1": round(float(c["csd_top1"]), 4),
        "clip_s": round(float(c["clip_s"]), 4),
        "lpips": round(float(c["lpips"]), 4),
        "same150_top1": round(float(sm["csd_top1"]), 4),
        "same150_dino_c": round(float(sm["dino_c"]), 4),
        "per_tgt_dino_s": {k[:3]: round(float(v["dino_s"]), 4) for k, v in s.get("per_target_cross120", {}).items()},
        "per_tgt_dino_c": {k[:3]: round(float(v["dino_c"]), 4) for k, v in s.get("per_target_cross120", {}).items()},
        "per_tgt_csd_top1": {k[:3]: round(float(v["csd_top1"]), 4) for k, v in s.get("per_target_cross120", {}).items()},
    }


def _routing_stats(sc_src: torch.Tensor, sub_sc: torch.Tensor, tid_idx: list[int]) -> dict:
    sims = torch.einsum("bd,kd->bk", F.normalize(sc_src.float(), dim=-1), F.normalize(sub_sc.float(), dim=-1))
    best = sims.argmax(dim=1)
    counts = [int((best == k).sum().item()) for k in range(8)]
    total = max(1, len(tid_idx))
    probs = [c / total for c in counts if c > 0]
    entropy = -sum(p * math.log(p) for p in probs)
    norm_entropy = entropy / math.log(8.0)

    c_norm = F.normalize(sub_sc.float(), dim=-1)
    c_mat = c_norm @ c_norm.T
    off_diag = c_mat[~torch.eye(8, dtype=torch.bool)]
    return {
        "counts": counts,
        "active_clusters": sum(1 for c in counts if c > 0),
        "max_cluster_share": round(max(counts) / total, 4),
        "norm_entropy": round(norm_entropy, 4),
        "centroid_offdiag_cos_mean": round(float(off_diag.mean().item()), 4),
        "centroid_offdiag_cos_max": round(float(off_diag.max().item()), 4),
        "assignments": best.tolist(),
    }


@torch.no_grad()
def audit_rococo_s150_routing(assets: dict, tasks: list[dict], device: str = "cuda") -> dict:
    """Action 2: Inspect K=8 sub-school routing distribution on the 120 Cross-style Rococo tasks."""
    cnx_bank = assets["bank"]
    cnx_gray_750 = assets["stiefel"]["test750"]["cnx_gray"].float()
    roc_idx = [i for i, t in enumerate(tasks) if t["target_style_id"] == 3 and t["source_style_id"] != 3]
    assert len(roc_idx) == 120, f"Expected 120 Rococo cross tasks, got {len(roc_idx)}"

    sc_cnx = F.avg_pool2d(cnx_gray_750[roc_idx], 4).flatten(1)
    cnx_stats = _routing_stats(sc_cnx, cnx_bank["sub_scene"][3], roc_idx)

    # Compare 417D style centroid dispersion on Rococo (tid=3)
    raw417_cnx = F.normalize(cnx_bank["sub_raw417"][3].float(), dim=-1)
    off_raw_cnx = (raw417_cnx @ raw417_cnx.T)[~torch.eye(8, dtype=torch.bool)]

    # Read-only comparison with legacy DINO routing on the exact same 120 Rococo tasks
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    raw_bank = build_or_load_raw_k8_bank(device="cpu")
    sc_dino = F.avg_pool2d(ts["dino_16"][roc_idx].float(), 4).flatten(1)
    dino_stats = _routing_stats(sc_dino, raw_bank["sub_scene"][3], roc_idx)

    raw417_dino = F.normalize(raw_bank["sub_raw417"][3].float(), dim=-1)
    off_raw_dino = (raw417_dino @ raw417_dino.T)[~torch.eye(8, dtype=torch.bool)]

    # Per-cluster breakdown on existing PCore_NoDINO_s150 eval.json
    per_cluster = {}
    s150_eval_p = OUT / "measured" / "PCore_NoDINO_s150" / "eval.json"
    if s150_eval_p.exists():
        ev = read_json(s150_eval_p)
        by_id = {r["task_id"]: r for r in ev.get("rows", [])}
        assigns = cnx_stats["assignments"]
        for k in range(8):
            rows_k = [by_id[tasks[idx]["task_id"]] for idx, cl in zip(roc_idx, assigns) if cl == k and tasks[idx]["task_id"] in by_id]
            if rows_k:
                per_cluster[f"c{k}"] = {
                    "n": len(rows_k),
                    "dino_s": round(sum(r["dino_s"] for r in rows_k) / len(rows_k), 4),
                    "dino_c": round(sum(r["dino_c"] for r in rows_k) / len(rows_k), 4),
                    "csd_top1": round(sum(int(r.get("target_top1", 0)) for r in rows_k) / len(rows_k), 4),
                }

    cnx_assign = cnx_stats.pop("assignments")
    dino_stats.pop("assignments")
    del ts, raw_bank

    audit = {
        "n_rococo_cross": len(roc_idx),
        "cnx_k8_routing": {
            **cnx_stats,
            "raw417_offdiag_cos_mean": round(float(off_raw_cnx.mean().item()), 4),
        },
        "legacy_dino_k8_routing": {
            **dino_stats,
            "raw417_offdiag_cos_mean": round(float(off_raw_dino.mean().item()), 4),
        },
        "s150_rococo_per_cluster": per_cluster,
        "collapsed_flag": bool(cnx_stats["norm_entropy"] < 0.70 or cnx_stats["max_cluster_share"] > 0.45),
        "conclusion": (
            "ROUTING_COLLAPSED"
            if (cnx_stats["norm_entropy"] < 0.70 or cnx_stats["max_cluster_share"] > 0.45)
            else "HEALTHY_K8_ROUTING_KEEP_BASELINE"
        ),
    }
    print(
        f"[Action 2 Rococo K=8] CNX counts={cnx_stats['counts']} normH={cnx_stats['norm_entropy']:.3f} "
        f"maxShare={cnx_stats['max_cluster_share']:.3f} | Legacy DINO counts={dino_stats['counts']} "
        f"normH={dino_stats['norm_entropy']:.3f} -> {audit['conclusion']}",
        flush=True,
    )
    _ = cnx_assign
    return audit


@torch.no_grad()
def _eval_pcore_knot(
    full_tag: str,
    sv: float,
    kw: dict,
    *,
    pcore: PCoreSLFUNet,
    ecore,
    raw_stats: torch.Tensor,
    priors: dict,
    ctx: dict,
    draft_cache: dict,
    wrong: bool = False,
    device: str = "cuda",
) -> dict:
    m_dir = OUT / "measured" / full_tag
    if not (m_dir / "summary_v32.json").exists():
        lam = round(float(kw["draft_lambda"]), 3)
        use_ecore_direct = (sv <= 0.60 and float(kw.get("tau0", 0.0)) >= 0.99)
        if (use_ecore_direct or kw["tau0"] > 0.0) and (lam, wrong) not in draft_cache:
            chunks = []
            for st in range(0, len(ctx["tasks"]), 32):
                sl = slice(st, min(st + 32, len(ctx["tasks"])))
                ti = (
                    pick_wrong_cross_tid(ctx["sid"][sl], ctx["tid"][sl]).to(device)
                    if wrong else ctx["tid"][sl].to(device)
                )
                chunks.append(ecore(
                    ctx["z_src"][sl].to(device).float(), ctx["c64"][sl].to(device).float(),
                    ctx["q32"][sl].to(device).float(), ti,
                    torch.full((sl.stop - sl.start,), lam, device=device),
                    raw_stats, priors, noise=ctx["eps"][sl].to(device).float(),
                ).cpu().half())
            draft_cache[(lam, wrong)] = torch.cat(chunks, 0)

        ze_pool = draft_cache.get((lam, wrong))
        writer = RawWriterV29(full_tag, dec=ctx["dec"], device=device)
        writer.path = OUT / "raw" / full_tag
        writer.path.mkdir(parents=True, exist_ok=True)
        kw_call = {k: v for k, v in kw.items() if k not in ("draft_lambda", "label")}
        for st in range(0, len(ctx["tasks"]), 32):
            sl = slice(st, min(st + 32, len(ctx["tasks"])))
            ti = (
                pick_wrong_cross_tid(ctx["sid"][sl], ctx["tid"][sl]).to(device)
                if wrong else ctx["tid"][sl].to(device)
            )
            u_st = match_cnx_k8_submode(ctx["cnx_gray"][sl].to(device).float(), ti, ctx["cnx_bank"])
            ze = ze_pool[sl].to(device).float() if kw["tau0"] > 0.0 else None
            zo = integrate_pcore_trajectory(
                pcore, ze, ctx["eps"][sl].to(device).float(),
                ctx["y16"][sl].to(device).float(), ctx["q32"][sl].to(device).float(),
                ti, u_st, steps=6, solver="dpm2m", **kw_call,
            )
            writer.write_batch(zo, ctx["tasks"][sl])
        writer.finalize(arm=full_tag, s=sv, wrong=wrong, schedule=kw)
        summary = run_measure_subprocess(OUT / "raw" / full_tag, m_dir, arm_name=full_tag, device=device)
        save_json(m_dir / "summary_v32.json", summary)

    res = _enrich_arm_metrics(full_tag)
    res["schedule"] = kw
    print(
        f"[Calib] {full_tag:28s} | C={res['dino_c']:.4f} S={res['dino_s']:.4f} Top5={res['dino_s_top5']:.4f} "
        f"CSLS={res['csls_k10']:.4f} Top1={res['csd_top1']*100:5.2f}% LP={res['lpips']:.4f} Same={res['same150_top1']*100:5.1f}%",
        flush=True,
    )
    return res


@torch.no_grad()
def bench_cold_start_rgb_to_rgb(
    pcore: PCoreSLFUNet,
    ecore,
    raw_stats: torch.Tensor,
    priors: dict,
    assets: dict,
    w_luma: torch.Tensor,
    b_luma: torch.Tensor,
    s085_kw: dict,
    *,
    device: str = "cuda",
    warmup: int = 6,
    repeats: int = 20,
) -> dict:
    """Action 3: Honest Cold-Start RGB->RGB E2E latency on 4090 (SD-VAE Encoder + ConvNeXt-Stage3 + Flow + S10)."""
    vae = load_a0_encoder(device)
    cnx_ext = ConvNeXtTinyStage3Extractor(device=device).eval()
    dec = load_s10_decoder(device)
    w_stiefel = assets["stiefel"]["W_stiefel_cnx"].to(device).float()
    cnx_bank = assets["bank"]

    kw_s085 = {k: v for k, v in s085_kw.items() if k not in ("draft_lambda", "label")}
    kw_s150 = {k: v for k, v in default_knob_schedule(1.50, use_gamma=True).items() if k != "draft_lambda"}
    lam_85 = float(s085_kw["draft_lambda"])

    def _sync():
        torch.cuda.synchronize(device)

    report = {}
    for bs in (1, 16):
        rgb_in = torch.rand(bs, 3, 512, 512, device=device)
        tid = torch.full((bs,), 2, dtype=torch.long, device=device)
        eps = torch.randn(bs, 4, 64, 64, device=device)
        lam_b = torch.full((bs,), lam_85, device=device)

        samples = []
        for it in range(warmup + repeats):
            _sync(); t0 = time.perf_counter()
            z_src = (vae.encode((rgb_in.half() * 2.0 - 1.0)).latent_dist.mean * 0.18215).float()
            _sync(); t_enc = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            c64 = rgb_to_structure_64(rgb_in)
            y16 = project_latent_y16_lcn(z_src, w_luma, b_luma)
            _sync(); t_struct = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            p16_gray = cnx_ext.extract_gray_layout(rgb_in)
            q32 = extract_cnx_q32(p16_gray, w_stiefel)
            _sync(); t_cnx = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            u_st = match_cnx_k8_submode(p16_gray, tid, cnx_bank)
            _sync(); t_k8 = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            ze = ecore(z_src, c64, q32, tid, lam_b, raw_stats, priors, noise=eps)
            _sync(); t_ec = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            zo_85 = integrate_pcore_trajectory(pcore, ze, eps, y16, q32, tid, u_st, steps=6, solver="dpm2m", **kw_s085)
            _sync(); t_pc6 = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            zo_150 = integrate_pcore_trajectory(pcore, None, eps, y16, q32, tid, u_st, steps=6, solver="dpm2m", **kw_s150)
            _sync(); t_pc6_tau0 = (time.perf_counter() - t0) * 1000.0

            _sync(); t0 = time.perf_counter()
            _ = decode_s10(dec, zo_85, batch=bs, output_cpu=False)
            _sync(); t_dec = (time.perf_counter() - t0) * 1000.0
            _ = zo_150

            if it >= warmup:
                e2e_ecore = t_enc + t_struct + t_cnx + t_ec + t_dec
                e2e_pcore_mid = t_enc + t_struct + t_cnx + t_k8 + t_ec + t_pc6 + t_dec
                e2e_pcore_tau0 = t_enc + t_struct + t_cnx + t_k8 + t_pc6_tau0 + t_dec
                latent_pcore_mid = t_k8 + t_ec + t_pc6 + t_dec
                samples.append({
                    "vae_enc": t_enc / bs,
                    "struct_64_y16": t_struct / bs,
                    "cnx_stage3_q32": t_cnx / bs,
                    "k8_route": t_k8 / bs,
                    "ecore_1nfe": t_ec / bs,
                    "pcore_6nfe": t_pc6 / bs,
                    "s10_decode": t_dec / bs,
                    "ecore_cold_rgb_to_rgb": e2e_ecore / bs,
                    "pcore_mid_cold_rgb_to_rgb": e2e_pcore_mid / bs,
                    "pcore_tau0_cold_rgb_to_rgb": e2e_pcore_tau0 / bs,
                    "pcore_mid_latent_only": latent_pcore_mid / bs,
                })

        bs_stats = {}
        for k in samples[0]:
            vals = sorted(s[k] for s in samples)
            mean_v = sum(vals) / len(vals)
            p50_v = vals[len(vals) // 2]
            bs_stats[k] = {
                "mean_ms_per_img": round(mean_v, 3),
                "p50_ms_per_img": round(p50_v, 3),
                "ips_mean": round(1000.0 / mean_v, 1),
            }
        report[f"b{bs}"] = bs_stats
        print(
            f"[Cold-Start Latency b={bs:2d}] VAE={bs_stats['vae_enc']['mean_ms_per_img']:.2f}ms "
            f"CNX+Q32={bs_stats['cnx_stage3_q32']['mean_ms_per_img']:.2f}ms "
            f"EC={bs_stats['ecore_1nfe']['mean_ms_per_img']:.2f}ms "
            f"PC6={bs_stats['pcore_6nfe']['mean_ms_per_img']:.2f}ms "
            f"S10={bs_stats['s10_decode']['mean_ms_per_img']:.2f}ms | "
            f"ECore_RGB={bs_stats['ecore_cold_rgb_to_rgb']['mean_ms_per_img']:.2f}ms ({bs_stats['ecore_cold_rgb_to_rgb']['ips_mean']:.1f}/s) | "
            f"PCore_RGB={bs_stats['pcore_mid_cold_rgb_to_rgb']['mean_ms_per_img']:.2f}ms ({bs_stats['pcore_mid_cold_rgb_to_rgb']['ips_mean']:.1f}/s)",
            flush=True,
        )

    del vae, cnx_ext, dec
    gc.collect()
    torch.cuda.empty_cache()
    return report


def run_calibrate_and_audit(device: str = "cuda") -> dict:
    sanitize_cuda_env()
    seed_all(SEED_V32 + 300)
    t0 = time.monotonic()

    ecore_ckpt = OUT / "ecore/ECore_NoDINO/ECore_NoDINO_final.pt"
    pcore_ckpt = OUT / "pcore/PCore_NoDINO/PCore_NoDINO_s3500.pt"
    assets = build_or_load_cnx_assets(device=device)
    tasks, z_src, _ = tasks_and_sources()

    # Action 2: Rococo s=1.50 K=8 routing audit
    rococo_audit = audit_rococo_s150_routing(assets, tasks, device=device)

    # Load frozen Zero-DINO models & context
    ec_sv = torch.load(ecore_ckpt, map_location="cpu", weights_only=False)
    raw_stats = ec_sv["raw_stats"].to(device).float()
    priors = {k: v.to(device).float() for k, v in ec_sv["priors"].items()}
    ecore = build_student_model(ec_sv.get("arch", "unet"), raw_stats.shape[-1], device=device).eval().requires_grad_(False)
    ecore.load_state_dict(ec_sv["ema"], strict=True)

    pc_sv = torch.load(pcore_ckpt, map_location="cpu", weights_only=False)
    pcore = PCoreSLFUNet(base_dim=144, u_dim=417, cond_dim=320, use_gamma=True, normalize_u=True).to(device).eval().requires_grad_(False)
    pcore.load_state_dict(pc_sv["ema"], strict=True)

    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ts = load_cache("runs/v18/cache/test750_struct_cache.pt")
    w_luma = v18["luma_proj"]["w"].float()
    b_luma = v18["luma_proj"]["b"].float()
    dec = load_s10_decoder(device)

    ctx = {
        "tasks": tasks,
        "z_src": z_src,
        "sid": torch.tensor([t["source_style_id"] for t in tasks], dtype=torch.long),
        "tid": torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long),
        "y16": project_latent_y16_lcn(z_src.float(), w_luma, b_luma),
        "c64": ts["c_64"].float(),
        "q32": assets["stiefel"]["test750"]["q32"].float(),
        "cnx_gray": assets["stiefel"]["test750"]["cnx_gray"].float(),
        "cnx_bank": assets["bank"],
        "eps": torch.randn(z_src.shape, generator=torch.Generator().manual_seed(EVAL_SEED)),
        "dec": dec,
    }
    draft_cache: dict[tuple[float, bool], torch.Tensor] = {}

    # Action 1: Calibrate s=0.85 mid-range knot on PCore_NoDINO (target DINO-C >= 0.612 & CSD Top-1 >= 66%)
    cands_085 = [
        ("PCore_NoDINO_s085_c1", {"draft_lambda": 0.90, "tau0": 0.725, "ws": 4.40, "wc": 1.80, "wsp": 1.95, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.86}),
        ("PCore_NoDINO_s085_c2", {"draft_lambda": 0.95, "tau0": 0.730, "ws": 4.60, "wc": 1.60, "wsp": 2.00, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.86}),
        ("PCore_NoDINO_s085_c3", {"draft_lambda": 0.92, "tau0": 0.715, "ws": 4.20, "wc": 1.70, "wsp": 1.90, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.85}),
        ("PCore_NoDINO_s085_c4", {"draft_lambda": 1.00, "tau0": 0.735, "ws": 4.80, "wc": 1.50, "wsp": 2.05, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.88}),
        ("PCore_NoDINO_s085_c5", {"draft_lambda": 0.88, "tau0": 0.740, "ws": 5.00, "wc": 1.40, "wsp": 2.10, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.88}),
        ("PCore_NoDINO_s085_c8", {"draft_lambda": 1.00, "tau0": 0.800, "ws": 3.80, "wc": 2.80, "wsp": 1.95, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.92}),
        ("PCore_NoDINO_s085_c9", {"draft_lambda": 1.00, "tau0": 0.825, "ws": 3.50, "wc": 3.40, "wsp": 1.95, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.93}),
        ("PCore_NoDINO_s085_c10", {"draft_lambda": 0.98, "tau0": 0.790, "ws": 4.00, "wc": 2.60, "wsp": 2.00, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.92}),
        ("PCore_NoDINO_s085_c11", {"draft_lambda": 1.00, "tau0": 0.815, "ws": 4.20, "wc": 3.20, "wsp": 2.05, "rescale_phi": 0.0, "gamma": 1.0, "lscale": 0.93}),
    ]
    calib_runs = {}
    for tag, kw in cands_085:
        calib_runs[tag] = _eval_pcore_knot(tag, 0.85, kw, pcore=pcore, ecore=ecore, raw_stats=raw_stats, priors=priors, ctx=ctx, draft_cache=draft_cache, device=device)
    for existing_tag in ("PCore_NoDINO_s085_c6", "PCore_NoDINO_s085_c7"):
        if (OUT / "measured" / existing_tag / "summary_v32.json").exists():
            calib_runs[existing_tag] = _enrich_arm_metrics(existing_tag)
            calib_runs[existing_tag]["schedule"] = read_json(OUT / "raw" / existing_tag / "meta.json").get("schedule", {})

    def _pick_winner(pool: dict[str, dict]) -> tuple[str, dict]:
        feasible = [(k, v) for k, v in pool.items() if v["dino_c"] >= 0.612 and v["csd_top1"] >= 0.660]
        if feasible:
            return max(feasible, key=lambda kv: (kv[1]["dino_s"], kv[1]["csd_top1"], kv[1]["dino_c"]))
        return max(
            pool.items(),
            key=lambda kv: min(0.0, kv[1]["dino_c"] - 0.612) * 3.0 + min(0.0, kv[1]["csd_top1"] - 0.660) + 0.3 * kv[1]["dino_s"],
        )

    best_tag, best_res = _pick_winner(calib_runs)
    if not (best_res["dino_c"] >= 0.612 and best_res["csd_top1"] >= 0.660) and "PCore_NoDINO_s085_c6" not in calib_runs:
        bkw = dict(best_res["schedule"])
        d_tau = +0.020 if best_res["dino_c"] < 0.612 else -0.015
        d_ws = +0.50 if best_res["csd_top1"] < 0.660 else -0.20
        d_wc = +0.25 if best_res["dino_c"] < 0.612 else -0.20
        adapt_cands = [
            ("PCore_NoDINO_s085_c6", {
                "draft_lambda": min(1.0, round(float(bkw["draft_lambda"]) + (0.05 if best_res["csd_top1"] < 0.660 else 0.0), 3)),
                "tau0": round(max(0.68, min(0.78, float(bkw["tau0"]) + d_tau)), 4),
                "ws": round(float(bkw["ws"]) + d_ws, 3),
                "wc": round(max(1.2, float(bkw["wc"]) + d_wc), 3),
                "wsp": round(float(bkw["wsp"]) + 0.10, 3),
                "rescale_phi": 0.0,
                "gamma": 1.0,
                "lscale": round(float(bkw["lscale"]) + (0.02 if best_res["dino_c"] < 0.612 else -0.01), 3),
            }),
            ("PCore_NoDINO_s085_c7", {
                "draft_lambda": 1.00,
                "tau0": round(max(0.68, min(0.79, float(bkw["tau0"]) + d_tau + 0.015)), 4),
                "ws": round(float(bkw["ws"]) + 0.70, 3),
                "wc": round(max(1.3, float(bkw["wc"]) + 0.10), 3),
                "wsp": round(float(bkw["wsp"]) + 0.15, 3),
                "rescale_phi": 0.0,
                "gamma": 1.0,
                "lscale": round(float(bkw["lscale"]) + 0.02, 3),
            }),
        ]
        for tag, kw in adapt_cands:
            calib_runs[tag] = _eval_pcore_knot(tag, 0.85, kw, pcore=pcore, ecore=ecore, raw_stats=raw_stats, priors=priors, ctx=ctx, draft_cache=draft_cache, device=device)
        best_tag, best_res = _pick_winner(calib_runs)

    s085_kw = dict(best_res["schedule"])
    print(f"[Action 1 Winner] {best_tag}: {s085_kw} -> C={best_res['dino_c']:.4f} S={best_res['dino_s']:.4f} Top1={best_res['csd_top1']*100:.2f}%", flush=True)

    # Smooth mid-spectrum neighboring knots + wrong-label check on calibrated s085
    s100_kw = default_knob_schedule(1.00, use_gamma=True)
    s075_cal_kw = {
        "draft_lambda": round(0.70 * float(s085_kw["draft_lambda"]) + 0.30 * 0.50, 3),
        "tau0": round(min(0.84, float(s085_kw["tau0"]) + 0.035), 4),
        "ws": round(max(3.2, float(s085_kw["ws"]) - 0.40), 3),
        "wc": round(min(3.6, float(s085_kw["wc"]) + 0.50), 3),
        "wsp": round(float(s085_kw["wsp"]) - 0.05, 3),
        "rescale_phi": 0.0,
        "gamma": 1.0,
        "lscale": round(min(0.93, float(s085_kw["lscale"]) + 0.02), 3),
    }
    s093_cal_kw = {
        k: round(0.5 * (float(s085_kw[k]) + float(s100_kw[k])), 4 if k == "tau0" else 3)
        for k in ("draft_lambda", "tau0", "ws", "wc", "wsp", "rescale_phi", "gamma", "lscale")
    }

    sfx = "cal" if best_tag == "PCore_NoDINO_s085_c6" else f"cal_{best_tag.split('_')[-1]}"
    s075_tag = f"PCore_NoDINO_s075_{sfx}"
    s093_tag = f"PCore_NoDINO_s093_{sfx}"
    s085_wrong_tag = "PCore_NoDINO_s085_cal_wrong" if best_tag == "PCore_NoDINO_s085_c6" else f"{best_tag}_wrong"

    extra_knots = [
        (s075_tag, 0.75, s075_cal_kw, False),
        (s093_tag, 0.93, s093_cal_kw, False),
        (s085_wrong_tag, 0.85, s085_kw, True),
    ]
    extra_res = {}
    for full_tag, sv, kw, wrong in extra_knots:
        extra_res[full_tag] = _eval_pcore_knot(
            full_tag, sv, kw, pcore=pcore, ecore=ecore, raw_stats=raw_stats, priors=priors,
            ctx=ctx, draft_cache=draft_cache, wrong=wrong, device=device,
        )

    del dec, ctx, draft_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Action 3A: Cold-start RGB->RGB latency benchmark on 4090
    cold_latency = bench_cold_start_rgb_to_rgb(
        pcore, ecore, raw_stats, priors, assets, w_luma, b_luma, s085_kw, device=device,
    )

    # Action 3B: Full spectrum ledger with CSLS k=10 & DINO-S Top-5 Mean
    # Discover existing measured ECore / PCore arms cleanly
    ecore_measured = sorted(p.name for p in (OUT / "measured").iterdir() if p.is_dir() and p.name.startswith("ECore_NoDINO") and (p / "summary_v32.json").exists())
    spectrum_arms = ecore_measured + [
        "PCore_NoDINO_s060",
        "PCore_NoDINO_s075",
        s075_tag,
        "PCore_NoDINO_s085",
        best_tag,
        s093_tag,
        "PCore_NoDINO_s100",
        "PCore_NoDINO_s125",
        "PCore_NoDINO_s135",
        "PCore_NoDINO_s150",
        "PCore_NoDINO_s085_wrong",
        s085_wrong_tag,
        "PCore_NoDINO_s150_wrong",
    ]
    full_spectrum = {}
    seen = set()
    for arm in spectrum_arms:
        if arm in seen or not (OUT / "measured" / arm / "summary_v32.json").exists():
            continue
        seen.add(arm)
        full_spectrum[arm] = _enrich_arm_metrics(arm)
        if arm in calib_runs:
            full_spectrum[arm]["schedule"] = calib_runs[arm]["schedule"]
        elif arm in extra_res:
            full_spectrum[arm]["schedule"] = extra_res[arm]["schedule"]

    # Print final summary table
    print("\n=== V32 ZERO-DINO CALIBRATED SPECTRUM ===", flush=True)
    for arm, m in full_spectrum.items():
        print(
            f"  {arm:28s} | C={m['dino_c']:.4f} S={m['dino_s']:.4f} Top5={m['dino_s_top5']:.4f} "
            f"CSLS={m['csls_k10']:.4f} Top1={m['csd_top1']*100:5.2f}% LP={m['lpips']:.4f} Same={m['same150_top1']*100:5.1f}%",
            flush=True,
        )

    final_payload = {
        "updated_utc": utc(),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "rococo_s150_k8_audit": rococo_audit,
        "s085_calibration": {
            "winner_arm": best_tag,
            "winner_schedule": s085_kw,
            "winner_metrics": best_res,
            "s075_cal_schedule": s075_cal_kw,
            "s093_cal_schedule": s093_cal_kw,
            "candidates": calib_runs,
        },
        "spectrum": full_spectrum,
        "cold_start_latency_4090": cold_latency,
    }
    save_json(OUT / "v32_final_ledger.json", final_payload)
    return final_payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_calibrate_and_audit(device=args.device)


if __name__ == "__main__":
    main()
