"""Round-5 Validation: Condition-Aligned Texture Supervision (P17-P20) screening, All750, Holdout-750 & 10k cluster bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.pipeline import make_optimized_pipeline
from src.infra.experiments.eval_p1_2x2 import load_cached_sources, prepare_joint_bundle
from src.infra.experiments.eval_p3_schedule_search import stratified_subset, subset_metrics
from src.infra.experiments.eval_p3_validate import apply_recipe, eval_arm_grid, interp_at_c, run_holdout_2b
from src.infra.experiments.eval_p4_validate import cluster_paired_bootstrap_10k, plot_fig1, prepare_step_bundle, sha256_file
from src.utils.runtime import read_json, save_json

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e-arm", default="E00_pixel4_frozen")
    ap.add_argument("--recipe-json", type=Path, default=Path("runs/p_temporal_dropout_8h_20261212/p11_infer_search/best_p11_recipe.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("runs/p_cond_aligned_swd_20261212/validation"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--referee-batch", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = (ROOT / args.output_dir) if not args.output_dir.is_absolute() else args.output_dir
    if args.smoke:
        out_dir = ROOT / "runs/p5_val_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe_p = ROOT / args.recipe_json
    recipe = read_json(recipe_p) if recipe_p.is_file() else {
        "d_lam": 0.15, "d_tau0": 0.0083, "w_mul": 1.20, "late_boost": 0.00
    }

    all_tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    eps_all = _eval_eps_750(len(all_tasks))
    id_to_idx = {t["task_id"]: i for i, t in enumerate(all_tasks)}

    if args.smoke:
        arms = [("P17", "P17_p11_swd33")]
        cal_tasks = stratified_subset(all_tasks, 5)
        steps_screen = [3500]
        knobs_cal = [0.90]
    else:
        arms = [
            ("P17", "P17_p11_swd33"),
            ("P18", "P18_p15_swd33"),
            ("P19", "P19_p15_swd06"),
            ("P20", "P20_p15_swd33_cap40"),
        ]
        cal_tasks = stratified_subset(all_tasks, 40)  # 200 tasks
        steps_screen = [3000, 3500]
        knobs_cal = [0.85, 0.90, 1.00]

    eps_cal = torch.stack([eps_all[id_to_idx[t["task_id"]]] for t in cal_tasks])
    specs_cal = [("2b", k, apply_recipe(k, recipe)) for k in knobs_cal]

    ckpt_sha = {}
    screen_results = {}
    best_step_for_arm = {}
    for label, p_arm in arms:
        best_s, best_bss = 3500, -1.0
        for st in steps_screen:
            bdir = out_dir / f"bundle_{label}_s{st}"
            ckpt_p = prepare_step_bundle(args.e_arm, p_arm, st, bdir)
            ckpt_sha[f"{label}_s{st}"] = {"path": str(ckpt_p), "sha256": sha256_file(ckpt_p)}
            pipe = make_optimized_pipeline(bundle_dir=bdir, device="cuda:0", load_pcore=True, compile_mode="")
            sc = load_cached_sources(pipe, cal_tasks, args.batch_size)
            res = eval_arm_grid(pipe, f"{label}_st{st}", cal_tasks, sc, eps_cal, specs_cal,
                                out_dir / "stage1_screen", args.batch_size, args.referee_batch)
            screen_results.update(res)
            pk = max(v["all"]["bss"] for v in res.values())
            if pk > best_bss:
                best_bss, best_s = pk, st
            del pipe, sc
            torch.cuda.empty_cache()
        best_step_for_arm[label] = {"best_step": best_s, "peak_bss_200": best_bss, "p_arm": p_arm}

    ranked = sorted(best_step_for_arm.keys(), key=lambda k: best_step_for_arm[k]["peak_bss_200"], reverse=True)
    top1_lbl = ranked[0]
    top2_lbl = ranked[1] if len(ranked) > 1 else ranked[0]

    cond_diag = {}
    for label, p_arm in arms:
        cfg = json.loads((ROOT / f"configs/training/{p_arm}.json").read_text())
        dp = ROOT / cfg["output_dir"] / cfg["run_name"] / "p" / p_arm / "cond_diag.jsonl"
        if dp.is_file():
            rows = [json.loads(l) for l in dp.read_text().splitlines() if l.strip()]
            cond_diag[label] = rows[-1] if rows else {}

    full_results = {}
    iso_table = {}
    bootstrap = {}
    holdout_results = {}

    if not args.smoke:
        knobs_8 = [0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.10, 1.25]
        eval_jobs = [
            ("P11_ref", "P11_dc65_k8", None, [("2b", k, apply_recipe(k, recipe)) for k in knobs_8]),
            (top1_lbl, best_step_for_arm[top1_lbl]["p_arm"], best_step_for_arm[top1_lbl]["best_step"],
             [("2b", k, apply_recipe(k, recipe)) for k in knobs_8] + [("4b", k, apply_recipe(k, recipe)) for k in (1.00, 1.25)]),
        ]
        if top2_lbl != top1_lbl:
            eval_jobs.append((
                top2_lbl, best_step_for_arm[top2_lbl]["p_arm"], best_step_for_arm[top2_lbl]["best_step"],
                [("2b", k, apply_recipe(k, recipe)) for k in knobs_8],
            ))

        curves_for_plot = {}
        for tag, p_arm, st_ov, specs in eval_jobs:
            bdir = out_dir / f"bundle_all750_{tag}"
            if st_ov is None:
                prepare_joint_bundle(args.e_arm, p_arm, bdir)
            else:
                prepare_step_bundle(args.e_arm, p_arm, st_ov, bdir)
            pipe = make_optimized_pipeline(bundle_dir=bdir, device="cuda:0", load_pcore=True, compile_mode="")
            sc_full = load_cached_sources(pipe, all_tasks, args.batch_size)
            res = eval_arm_grid(pipe, tag, all_tasks, sc_full, eps_all, specs,
                                out_dir / "all750", args.batch_size, args.referee_batch)
            full_results.update(res)
            pts_2b = sorted([v["all"] for v in res.values() if v["cfg_mode"] == "2b"], key=lambda x: x["dino_c"])
            curves_for_plot[tag] = pts_2b
            iso_table[tag] = interp_at_c(pts_2b, 0.6304)
            del pipe, sc_full
            torch.cuda.empty_cache()

        plot_fig1(curves_for_plot, out_dir / "fig1_p5_pareto.png")

        for s_kn in (0.90, 1.00):
            sk = f"{round(s_kn * 100):03d}"
            ea = out_dir / "all750/measured" / f"P11_ref_2b_s{sk}" / "eval.json"
            eb = out_dir / "all750/measured" / f"{top1_lbl}_2b_s{sk}" / "eval.json"
            if ea.is_file() and eb.is_file():
                bootstrap[f"{top1_lbl}_vs_P11_s{sk}"] = cluster_paired_bootstrap_10k(ea, eb, n_boot=10000)

        for tag in ("P11_ref", top1_lbl):
            pipe = make_optimized_pipeline(bundle_dir=out_dir / f"bundle_all750_{tag}", device="cuda:0", load_pcore=True, compile_mode="")
            holdout_results[tag] = run_holdout_2b(pipe, tag, [0.90, 1.00], recipe, out_dir, task_limit=750)
            del pipe
            torch.cuda.empty_cache()

    save_json(out_dir / "checkpoint_sha256.json", ckpt_sha)
    save_json(out_dir / "p5_validation_summary.json", {
        "recipe": recipe, "best_step_for_arm": best_step_for_arm, "ranked": ranked,
        "cond_diag": cond_diag, "screen_results": screen_results,
        "full_results": full_results, "iso_c6304": iso_table,
        "bootstrap_10k": bootstrap, "holdout": holdout_results,
    })

    if full_results:
        with (out_dir / "p5_all750.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["arm", "cfg_mode", "s", "dino_c", "dino_s", "csd_top1", "lpips", "bss"])
            for v in sorted(full_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
                a = v["all"]
                w.writerow([v["arm"], v["cfg_mode"], f"{v['s']:.2f}", f"{a['dino_c']:.6f}",
                            f"{a['dino_s']:.6f}", f"{a['csd_top1']:.6f}", f"{a['lpips']:.6f}", f"{a['bss']:.6f}"])

    lines = ["# WEAVE Round-5 (Condition-Aligned Texture Supervision) Final Report\n",
             f"**Champion**: `{top1_lbl}` (`{best_step_for_arm[top1_lbl]['p_arm']}`, step `{best_step_for_arm[top1_lbl]['best_step']}`)\n"]
    lines.append("## Stage 1: Checkpoint Screening (200-task)\n| Arm_Step | s | C | S | Top-1 | BSS |")
    lines.append("|---|---|---|---|---|---|")
    for v in sorted(screen_results.values(), key=lambda x: (x["arm"], x["s"])):
        a = v["all"]
        lines.append(f"| {v['arm']} | {v['s']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | **{a['bss']:.4f}** |")
    if full_results:
        lines.append("\n## Stage 2: Full All750 Curves\n| Curve | Mode | s | C | S | Top-1 | LPIPS | BSS |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for v in sorted(full_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
            a = v["all"]
            lines.append(f"| {v['arm']} | {v['cfg_mode']} | {v['s']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    if iso_table:
        lines.append("\n## Iso-Content Anchor (C = 0.6304)\n| Curve | DINO-S | Top-1 | LPIPS | BSS |")
        lines.append("|---|---|---|---|---|")
        for tag, iv in iso_table.items():
            if iv:
                lines.append(f"| {tag} | {iv['dino_s']:.4f} | {iv['csd_top1']*100:.2f}% | {iv['lpips']:.4f} | **{iv['bss']:.4f}** |")
    if bootstrap:
        lines.append("\n## Source-Cluster Paired Bootstrap (10,000 resamples, 95% CI)\n")
        for k, bdict in bootstrap.items():
            lines.append(f"- **{k}**: BSS diff `{bdict['bss']['mean_diff']:+.4f}` {bdict['bss']['ci95']}, DINO-S diff `{bdict['dino_s']['mean_diff']:+.4f}`, Top1 diff `{bdict['csd_top1']['mean_diff']*100:+.2f}pp`")
            uk = bdict.get("per_style", {}).get("Ukiyo_e")
            if uk:
                lines.append(f"  - `Ukiyo_e`: C `{uk['dino_c_diff']:+.4f}`, S `{uk['dino_s_diff']:+.4f}`, Top1 `{uk['top1_diff']*100:+.2f}pp`")
    if holdout_results:
        lines.append("\n## Holdout-750 Verification\n| Tag | C | S | Top-1 | LPIPS | BSS |")
        lines.append("|---|---|---|---|---|---|")
        for lbl, hdict in holdout_results.items():
            for tag, hd in sorted(hdict.items()):
                if "cross" in hd or "cross600" in hd:
                    a = subset_metrics(hd)
                    lines.append(f"| {tag} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | {a['lpips']:.4f} | **{a['bss']:.4f}** |")
    (out_dir / "P5_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("P5 VALIDATION DONE ->", out_dir / "P5_FINAL_REPORT.md")


if __name__ == "__main__":
    main()
