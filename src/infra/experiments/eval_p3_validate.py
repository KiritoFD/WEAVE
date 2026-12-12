"""Stages 4-6 of 10h plan: Fast calibration screening -> Full All750 -> Holdout-750 -> Paired bootstrap & report."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.pipeline import make_optimized_pipeline
from exp.v20.slf_flow import project_latent_y16_lcn
from exp.v32_nodino.build_cnx_assets import build_or_load_cnx_assets
from exp.v32_nodino.cnx_layout import ConvNeXtTinyStage3Extractor
from exp.v34_frontier.stage_a_startpoint import reconstruct_analytic_draft
from exp.v35_final import RawWriterV35
from exp.v35_final.common import (
    build_or_load_content_ablation_reps,
    build_or_load_holdout_spec,
    load_cache,
    make_v35_schedule,
    run_holdout_measure_subprocess,
)
from src.eval.ablation.cfg_branches import integrate_branches
from src.eval.ablation.interventions import mean_prototype
from src.eval.measure import measure_batch
from src.eval.metrics import enrich_rows, summarize_rows
from src.eval.runner import run_measure_batch_subprocess, summarize_measured_arm
from src.infra.experiments.eval_p1_2x2 import bss, load_cached_sources, prepare_joint_bundle
from src.infra.experiments.eval_p3_schedule_search import integrate_2b_custom, stratified_subset, subset_metrics
from src.utils import decode_s10, load_s10_decoder
from src.utils.protocol import EVAL_SEED
from src.utils.runtime import read_json, save_json

ROOT = Path(__file__).resolve().parents[3]


def apply_recipe(level: float, recipe: dict | None) -> dict:
    kw = make_v35_schedule(level, ws_mul=P8_LOCKED_CFG["ws_mul"],
                           wc_mul=P8_LOCKED_CFG["wc_mul"], dtau0=P8_LOCKED_CFG["dtau0"])
    if not recipe:
        return {**kw, "lam": float(kw["draft_lambda"]), "w_mul": 1.0, "late_boost": 0.0}
    lam = float(np.clip(float(kw["draft_lambda"]) + float(recipe.get("d_lam", 0.0)), 0.45, 0.95))
    tau0 = float(np.clip(float(kw["tau0"]) + float(recipe.get("d_tau0", 0.0)), 0.05, 0.90))
    return {**kw, "lam": lam, "tau0": tau0,
            "w_mul": float(recipe.get("w_mul", 1.0)), "late_boost": float(recipe.get("late_boost", 0.0))}


def interp_at_c(points: list[dict], target_c: float = 0.6304) -> dict | None:
    pts = sorted(points, key=lambda x: x["dino_c"])
    for a, b in zip(pts, pts[1:]):
        if a["dino_c"] <= target_c <= b["dino_c"]:
            u = (target_c - a["dino_c"]) / max(b["dino_c"] - a["dino_c"], 1e-6)
            return {
                "dino_c": target_c,
                "dino_s": (1 - u) * a["dino_s"] + u * b["dino_s"],
                "csd_top1": (1 - u) * a["csd_top1"] + u * b["csd_top1"],
                "lpips": (1 - u) * a["lpips"] + u * b["lpips"],
                "bss": bss(target_c, (1 - u) * a["dino_s"] + u * b["dino_s"], (1 - u) * a["csd_top1"] + u * b["csd_top1"]),
            }
    return None


def paired_bootstrap_ci(eval_a: Path, eval_b: Path, n_boot: int = 1000, seed: int = 42) -> dict:
    ra = read_json(eval_a)["rows"]
    rb = read_json(eval_b)["rows"]
    rng = np.random.default_rng(seed)
    n = len(ra)
    cross_mask = np.array([r["is_cross"] for r in ra], dtype=bool)
    dc_a, dc_b = np.array([r["dino_c"] for r in ra]), np.array([r["dino_c"] for r in rb])
    ds_a, ds_b = np.array([r["dino_s"] for r in ra]), np.array([r["dino_s"] for r in rb])
    t1_a, t1_b = np.array([r.get("target_top1", r.get("csd_top1")) for r in ra]), np.array([r.get("target_top1", r.get("csd_top1")) for r in rb])
    lp_a, lp_b = np.array([r["lpips"] for r in ra]), np.array([r["lpips"] for r in rb])

    def _agg(dc, ds, t1, lp, idx):
        c_i, s_i = idx[cross_mask[idx]], idx[~cross_mask[idx]]
        c_val = 0.8 * dc[c_i].mean() + 0.2 * dc[s_i].mean()
        s_val = 0.8 * ds[c_i].mean() + 0.2 * ds[s_i].mean()
        t_val = 0.8 * t1[c_i].mean() + 0.2 * t1[s_i].mean()
        l_val = 0.8 * lp[c_i].mean() + 0.2 * lp[s_i].mean()
        return c_val, s_val, t_val, l_val, bss(c_val, s_val, t_val)

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        va = _agg(dc_a, ds_a, t1_a, lp_a, idx)
        vb = _agg(dc_b, ds_b, t1_b, lp_b, idx)
        diffs.append([b - a for a, b in zip(va, vb)])
    arr = np.array(diffs)
    names = ["dino_c", "dino_s", "csd_top1", "lpips", "bss"]
    return {k: {"mean_diff": float(arr[:, i].mean()),
                "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))]}
            for i, k in enumerate(names)}


def eval_arm_grid(pipe, arm_label: str, tasks: list[dict], source_cache: dict, epsilon: torch.Tensor,
                  specs: list[tuple[str, float, dict]], out_dir: Path, batch_size: int, referee_batch: int) -> dict[str, dict]:
    raw_root = out_dir / "raw"
    meas_root = out_dir / "measured"
    pending = []
    for cfg_mode, level, c in specs:
        name = f"{arm_label}_{cfg_mode}_s{round(level * 100):03d}"
        if (meas_root / name / "summary_arm.json").is_file():
            continue
        raw_dir = raw_root / name
        if not (raw_dir / "meta.json").is_file():
            writer = RawWriterV35(name, dec=None, device="cuda:0", raw_root=raw_root, expected_tasks=len(tasks))
            lscale = 0.0 if cfg_mode == "2b" else float(c["lscale"])
            with torch.inference_mode():
                for offset in range(0, len(tasks), batch_size):
                    chunk = tasks[offset:offset + batch_size]
                    src_z = torch.stack([source_cache[t["source_rel_path"]]["z_s"] for t in chunk]).to("cuda:0")
                    c64 = torch.stack([source_cache[t["source_rel_path"]]["c64"] for t in chunk]).to("cuda:0")
                    layout = torch.stack([source_cache[t["source_rel_path"]]["g16"] for t in chunk]).to("cuda:0")
                    q32 = torch.stack([source_cache[t["source_rel_path"]]["q16"] for t in chunk]).to("cuda:0")
                    y16 = torch.stack([source_cache[t["source_rel_path"]]["y16"] for t in chunk]).to("cuda:0")
                    target = torch.tensor([t["target_style_id"] for t in chunk], device="cuda:0", dtype=torch.long)
                    eps = epsilon[offset:offset + len(chunk)].to("cuda:0")

                    draft = pipe._run_ecore(src_z, c64, q32, target, float(c["lam"]), eps)
                    start = reconstruct_analytic_draft(draft, target, pipe.priors_a, mode="A3")
                    style = mean_prototype(layout, target, pipe.cnx_bank, "none")
                    if cfg_mode == "2b":
                        latent, _ = integrate_2b_custom(
                            pipe, start, eps, torch.zeros_like(y16), torch.zeros_like(q32), target, style,
                            tau0=float(c["tau0"]), ws=float(c["ws"]), wc=float(c["wc"]), wsp=float(c["wsp"]),
                            rescale_phi=float(c["rescale_phi"]), gamma=float(c["gamma"]),
                            w_mul=float(c["w_mul"]), late_boost=float(c["late_boost"]),
                        )
                    else:
                        latent = integrate_branches(
                            pipe, start, eps, y16, q32, target, style,
                            tau0=float(c["tau0"]), ws=float(c["ws"]), wc=float(c["wc"]), wsp=float(c["wsp"]),
                            rescale_phi=float(c["rescale_phi"]), gamma=float(c["gamma"]),
                            lscale=lscale, steps=6, cfg_mode="4b",
                        )
                    rgb = pipe._decode_s10(latent)
                    writer.write_batch(latent, chunk, rgb_override=rgb)
            writer.finalize(arm=name, holdout=False, schedule=c, fcfg=P8_LOCKED_CFG)
            print(f"GENERATED {name} ({len(tasks)} tasks)", flush=True)
        pending.append((raw_dir, meas_root / name, name))

    if pending:
        if len(tasks) == 750:
            run_measure_batch_subprocess(pending, device="cuda:0", write_png=False,
                                         micro_batch=referee_batch, force=True)
        else:
            pairs = [(r, o) for r, o, _ in pending]
            raw_rows = measure_batch(pairs, device="cuda:0", write_png=False,
                                     limit=len(tasks), micro_batch=referee_batch)
            for (raw, out, name), rows in zip(pending, raw_rows):
                rows = enrich_rows(rows)
                summary = summarize_rows(rows, require_full=False, expected_sources=max(1, len(tasks) // 5))
                save_json(Path(out) / "eval.json", {
                    "n_total": len(rows), "n_cross": sum(r["is_cross"] for r in rows),
                    "n_same": sum(not r["is_cross"] for r in rows),
                    "task_ids": [r["task_id"] for r in rows],
                    "rows": rows, "summary": summary,
                })
                save_json(Path(out) / "summary_arm.json", summarize_measured_arm(name, Path(out), expected_total=len(tasks)))

    out = {}
    for cfg_mode, level, c in specs:
        name = f"{arm_label}_{cfg_mode}_s{round(level * 100):03d}"
        s = read_json(meas_root / name / "summary_arm.json")
        out[name] = {"arm": arm_label, "cfg_mode": cfg_mode, "s": level, "summary": s, "all": subset_metrics(s)}
    return out


def run_holdout_2b(pipe, arm_label: str, knobs: list[float], recipe: dict | None,
                   out_dir: Path, task_limit: int = 750) -> dict[str, dict]:
    spec = build_or_load_holdout_spec(device="cuda:0")
    tasks = spec["tasks"][:task_limit]
    src_idx = spec["src_idx"]
    v18 = load_cache("runs/v18/cache/ccf_pool_cache.pt")
    ho = v18["holdout"]
    z_src_ho = ho["z"][src_idx].float()
    c64_ho = ho["c_64"][src_idx].float()
    y16_ho = project_latent_y16_lcn(z_src_ho, v18["luma_proj"]["w"].float(), v18["luma_proj"]["b"].float())
    assets = build_or_load_cnx_assets(device="cuda:0")
    stiefel = assets["stiefel"]
    reps = build_or_load_content_ablation_reps(device="cuda:0")
    q16_ho = reps["holdout"]["stiefel"][src_idx].float()
    ho_gray = stiefel["holdout"].get("cnx_gray")
    if ho_gray is None:
        dec_tmp = load_s10_decoder("cuda:0")
        cnx_ext = ConvNeXtTinyStage3Extractor(device="cuda:0").eval()
        ho_gray = cnx_ext.extract_gray_layout(decode_s10(dec_tmp, ho["z"][src_idx].to("cuda:0").float(), batch=32, output_cpu=False)).cpu()
        del dec_tmp, cnx_ext
    else:
        ho_gray = ho_gray[src_idx]
    cnx_gray_ho = ho_gray.float()
    src_pos = torch.tensor([t["source_pos"] for t in tasks], dtype=torch.long)
    tid_all = torch.tensor([t["target_style_id"] for t in tasks], dtype=torch.long)
    eps_src = torch.randn(z_src_ho.shape, generator=torch.Generator().manual_seed(EVAL_SEED + 777))

    res = {}
    for level in knobs:
        tag = f"ho_{arm_label}_k1_2b_s{round(level * 100):03d}"
        m_dir = out_dir / "holdout/measured" / tag
        sum_p = m_dir / "summary_holdout.json"
        if sum_p.is_file():
            res[tag] = read_json(sum_p)
            continue
        c = apply_recipe(level, recipe)
        raw_root = out_dir / "holdout/raw"
        raw_dir = raw_root / tag
        if not (raw_dir / "meta.json").is_file() and not (m_dir / "eval.json").is_file():
            writer = RawWriterV35(tag, dec=None, device="cuda:0", raw_root=raw_root, expected_tasks=len(tasks))
            with torch.inference_mode():
                for st in range(0, len(tasks), 32):
                    sl = slice(st, min(st + 32, len(tasks)))
                    sp = src_pos[sl]
                    ti = tid_all[sl].to("cuda:0")
                    eps = eps_src[sp].to("cuda:0")
                    ze = pipe._run_ecore(z_src_ho[sp].to("cuda:0"), c64_ho[sp].to("cuda:0"), q16_ho[sp].to("cuda:0"), ti, float(c["lam"]), eps)
                    ze_start = reconstruct_analytic_draft(ze, ti, pipe.priors_a, mode="A3")
                    u_st = mean_prototype(cnx_gray_ho[sp].to("cuda:0"), ti, pipe.cnx_bank, "none")
                    zo, _ = integrate_2b_custom(
                        pipe, ze_start, eps, torch.zeros_like(y16_ho[sp].to("cuda:0")), torch.zeros_like(q16_ho[sp].to("cuda:0")),
                        ti, u_st, tau0=float(c["tau0"]), ws=float(c["ws"]), wc=float(c["wc"]), wsp=float(c["wsp"]),
                        rescale_phi=float(c["rescale_phi"]), gamma=float(c["gamma"]),
                        w_mul=float(c["w_mul"]), late_boost=float(c["late_boost"]),
                    )
                    rgb = pipe._decode_s10(zo)
                    writer.write_batch(zo, tasks[sl], rgb_override=rgb)
            writer.finalize(arm=tag, holdout=True, schedule=c, fcfg=P8_LOCKED_CFG)
        if len(tasks) == 750:
            try:
                res[tag] = run_holdout_measure_subprocess(raw_dir, m_dir, arm_name=tag, device="cuda:0", force=False)
            except ValueError:
                ev = read_json(m_dir / "eval.json")["summary"]
                c_m, s_m = ev["cross600"]["means"], ev["same150"]["means"]
                res[tag] = {
                    "cross": {"dino_c": c_m["dino_c"], "dino_s": c_m["dino_s"], "csd_top1": c_m["target_top1"], "lpips": c_m["lpips"]},
                    "same": {"dino_c": s_m["dino_c"], "dino_s": s_m["dino_s"], "csd_top1": s_m["target_top1"], "lpips": s_m["lpips"]},
                }
        else:
            res[tag] = {"n": len(tasks), "smoke": True}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e-arm", default="E00_pixel4_frozen")
    ap.add_argument("--recipe-json", type=Path, default=Path("runs/p_2b_aligned_10h_20261212/schedule_search/best_recipe.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("runs/p_2b_aligned_10h_20261212/validation"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--referee-batch", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = (ROOT / args.output_dir) if not args.output_dir.is_absolute() else args.output_dir
    if args.smoke:
        out_dir = ROOT / "runs/p3_val_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe_p = (ROOT / args.recipe_json) if not args.recipe_json.is_absolute() else args.recipe_json
    recipe = read_json(recipe_p) if recipe_p.is_file() else None

    all_tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    eps_all = _eval_eps_750(len(all_tasks))
    id_to_idx = {t["task_id"]: i for i, t in enumerate(all_tasks)}

    if args.smoke:
        arms = [("P00", "P00_b64_frozen")]
        cal_tasks = stratified_subset(all_tasks, 5)
        knobs_2b = [0.90]
        knobs_4b = []
    else:
        arms = [
            ("P00", "P00_b64_frozen"),
            ("P11", "P11_dc65_k8"),
            ("P12", "P12_dc30_k1"),
            ("P13", "P13_dc65_k1"),
        ]
        cal_tasks = stratified_subset(all_tasks, 40)  # 200 tasks
        knobs_2b = [0.80, 0.90, 1.00, 1.25]
        knobs_4b = [1.00, 1.25]

    eps_cal = torch.stack([eps_all[id_to_idx[t["task_id"]]] for t in cal_tasks])
    specs_cal = [("2b", k, apply_recipe(k, recipe)) for k in knobs_2b] + [("4b", k, apply_recipe(k, recipe)) for k in knobs_4b]

    # Stage 4: Fast Calibration Screening (200 tasks)
    cal_results = {}
    arm_scores = {}
    for label, p_arm in arms:
        bundle_dir = out_dir / f"bundle_{label}"
        prepare_joint_bundle(args.e_arm, p_arm, bundle_dir)
        pipe = make_optimized_pipeline(bundle_dir=bundle_dir, device="cuda:0", load_pcore=True, compile_mode="")
        sc = load_cached_sources(pipe, cal_tasks, args.batch_size)
        res = eval_arm_grid(pipe, label, cal_tasks, sc, eps_cal, specs_cal, out_dir / "cal_200", args.batch_size, args.referee_batch)
        cal_results.update(res)
        pts_2b = [v["all"] for v in res.values() if v["cfg_mode"] == "2b"]
        peak_bss = max(p["bss"] for p in pts_2b)
        iso = interp_at_c(pts_2b, 0.6304)
        arm_scores[label] = {"peak_bss": peak_bss, "iso_c6304": iso}
        del pipe, sc
        torch.cuda.empty_cache()

    # Select top 2 new arms for Full All750 (plus P00 baseline)
    new_labels = [lbl for lbl, _ in arms if lbl != "P00"]
    ranked_new = sorted(new_labels, key=lambda l: arm_scores[l]["peak_bss"], reverse=True)
    finalists = ["P00"] + ranked_new[:2]

    full_results = {}
    bootstrap = {}
    holdout_results = {}
    if not args.smoke:
        specs_full = [("2b", k, apply_recipe(k, recipe)) for k in knobs_2b] + [("4b", k, apply_recipe(k, recipe)) for k in knobs_4b]
        for label, p_arm in arms:
            if label not in finalists:
                continue
            bundle_dir = out_dir / f"bundle_{label}"
            pipe = make_optimized_pipeline(bundle_dir=bundle_dir, device="cuda:0", load_pcore=True, compile_mode="")
            sc_full = load_cached_sources(pipe, all_tasks, args.batch_size)
            res = eval_arm_grid(pipe, label, all_tasks, sc_full, eps_all, specs_full, out_dir / "all750", args.batch_size, args.referee_batch)
            full_results.update(res)
            del pipe, sc_full
            torch.cuda.empty_cache()

        best_new = ranked_new[0]
        for s_kn in (0.90, 1.00):
            ea = out_dir / "all750/measured" / f"P00_2b_s{round(s_kn*100):03d}" / "eval.json"
            eb = out_dir / "all750/measured" / f"{best_new}_2b_s{round(s_kn*100):03d}" / "eval.json"
            if ea.is_file() and eb.is_file():
                bootstrap[f"{best_new}_vs_P00_s{round(s_kn*100):03d}"] = paired_bootstrap_ci(ea, eb)

        # Holdout-750 on P00 and best_new
        for label in ("P00", best_new):
            pipe = make_optimized_pipeline(bundle_dir=out_dir / f"bundle_{label}", device="cuda:0", load_pcore=True, compile_mode="")
            holdout_results[label] = run_holdout_2b(pipe, label, [0.90, 1.00], recipe, out_dir, task_limit=750)
            del pipe
            torch.cuda.empty_cache()
    else:
        pipe = make_optimized_pipeline(bundle_dir=out_dir / "bundle_P00", device="cuda:0", load_pcore=True, compile_mode="")
        holdout_results["P00"] = run_holdout_2b(pipe, "P00", [0.90], recipe, out_dir, task_limit=20)
        del pipe
        torch.cuda.empty_cache()

    save_json(out_dir / "p3_validation_summary.json", {
        "recipe": recipe, "arm_scores_cal200": arm_scores, "finalists": finalists,
        "cal_results": cal_results, "full_results": full_results,
        "bootstrap": bootstrap, "holdout": holdout_results,
    })

    # Write CSV & Markdown report
    if full_results:
        with (out_dir / "p3_all750.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["arm", "cfg_mode", "s", "dino_c", "dino_s", "csd_top1", "lpips", "bss"])
            for v in sorted(full_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
                a = v["all"]
                w.writerow([v["arm"], v["cfg_mode"], f"{v['s']:.2f}", f"{a['dino_c']:.6f}",
                            f"{a['dino_s']:.6f}", f"{a['csd_top1']:.6f}", f"{a['lpips']:.6f}", f"{a['bss']:.6f}"])

    lines = ["# WEAVE Round-3 (10h 2B-Aligned P-Core) Final Report\n"]
    lines.append("## Calibration Screening (200-task Stratified)\n| Arm | Mode | s | C | S | Top-1 | LPIPS | BSS |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for v in sorted(cal_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
        a = v["all"]
        lines.append(f"| {v['arm']} | {v['cfg_mode']} | {v['s']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    if full_results:
        lines.append("\n## Full All750 Finalists\n| Arm | Mode | s | C | S | Top-1 | LPIPS | BSS |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for v in sorted(full_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
            a = v["all"]
            lines.append(f"| {v['arm']} | {v['cfg_mode']} | {v['s']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    if bootstrap:
        lines.append("\n## Paired Bootstrap (95% CI vs P00)\n")
        for k, bdict in bootstrap.items():
            lines.append(f"- **{k}**: BSS diff `{bdict['bss']['mean_diff']:+.4f}` {bdict['bss']['ci95']}, Top1 diff `{bdict['csd_top1']['mean_diff']*100:+.2f}pp`")
    if holdout_results and not args.smoke:
        lines.append("\n## Holdout-750 Verification\n| Tag | C | S | Top-1 | LPIPS | BSS |")
        lines.append("|---|---|---|---|---|---|")
        for lbl, hdict in holdout_results.items():
            for tag, hd in sorted(hdict.items()):
                if "cross" in hd or "cross600" in hd:
                    a = subset_metrics(hd)
                    lines.append(f"| {tag} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    (out_dir / "P3_10H_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("P3 VALIDATION DONE ->", out_dir / "P3_10H_FINAL_REPORT.md")


if __name__ == "__main__":
    main()
