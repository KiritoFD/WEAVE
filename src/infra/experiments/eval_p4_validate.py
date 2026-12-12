"""Stages 3 & 4 of Round-4 8h plan: Checkpoint screening, All750 curves, Holdout-750, 10k cluster bootstrap, Fig. 1 & archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from exp.deploy_v35 import P8_LOCKED_CFG
from exp.deploy_v35.eval_gate import _eval_eps_750
from exp.deploy_v35.pipeline import make_optimized_pipeline
from exp.v34_frontier.stage_a_startpoint import reconstruct_analytic_draft
from exp.v35_final import RawWriterV35
from exp.v35_final.common import make_v35_schedule
from src.eval.ablation.interventions import mean_prototype
from src.infra.experiments.eval_joint_pair import build_joint_base_bundle, ensure_posthoc
from src.infra.experiments.eval_p1_2x2 import bss, load_cached_sources, prepare_joint_bundle
from src.infra.experiments.eval_p3_schedule_search import integrate_2b_custom, stratified_subset, subset_metrics
from src.infra.experiments.eval_p3_validate import apply_recipe, eval_arm_grid, interp_at_c, run_holdout_2b
from src.train.trajectory.posthoc import reconstruct
from src.utils.runtime import read_json, save_json

ROOT = Path(__file__).resolve().parents[3]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_step_bundle(e_arm: str, p_arm: str, step: int, bundle_dir: Path) -> Path:
    import os
    e_ckpt, _, _, _ = ensure_posthoc(e_arm, "E")
    cfg = json.loads((ROOT / f"configs/training/{p_arm}.json").read_text())
    tr = ROOT / cfg["output_dir"] / cfg["run_name"] / "p" / p_arm
    beta = float(cfg["p"]["posthoc_beta"])
    derived = tr / "derived" / f"snapshot_ema_b{round(beta * 1000)}_s{step}.pt"
    if not derived.is_file():
        reconstruct(tr, derived, beta=beta, step=step)
    build_joint_base_bundle(ROOT / "runs/deploy_bundle_v35", bundle_dir, e_ckpt)
    manifest_path = bundle_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    dst_p = bundle_dir / "pcore.pt"
    if dst_p.is_symlink() or dst_p.exists():
        dst_p.unlink()
    os.symlink(derived.resolve(), dst_p)
    manifest["assets"]["pcore.pt"] = {
        "source_rel": derived.relative_to(ROOT).as_posix(),
        "bytes": derived.stat().st_size,
        "sha256": sha256_file(derived),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return derived


def cluster_paired_bootstrap_10k(eval_a: Path, eval_b: Path, n_boot: int = 10000, seed: int = 42) -> dict:
    ra = read_json(eval_a)["rows"]
    rb = read_json(eval_b)["rows"]
    # Group by source image (src_stem) for source-cluster bootstrap
    clusters: dict[str, list[int]] = {}
    for i, r in enumerate(ra):
        clusters.setdefault(r["src_stem"], []).append(i)
    cl_list = [np.array(v, dtype=np.int64) for v in clusters.values()]
    n_cl = len(cl_list)

    cross_mask = np.array([r["is_cross"] for r in ra], dtype=bool)
    dc_a = np.array([r["dino_c"] for r in ra], dtype=np.float64)
    dc_b = np.array([r["dino_c"] for r in rb], dtype=np.float64)
    ds_a = np.array([r["dino_s"] for r in ra], dtype=np.float64)
    ds_b = np.array([r["dino_s"] for r in rb], dtype=np.float64)
    t1_a = np.array([r.get("target_top1", r.get("csd_top1")) for r in ra], dtype=np.float64)
    t1_b = np.array([r.get("target_top1", r.get("csd_top1")) for r in rb], dtype=np.float64)
    lp_a = np.array([r["lpips"] for r in ra], dtype=np.float64)
    lp_b = np.array([r["lpips"] for r in rb], dtype=np.float64)

    def _agg(dc, ds, t1, lp, idx):
        c_i, s_i = idx[cross_mask[idx]], idx[~cross_mask[idx]]
        c_val = 0.8 * dc[c_i].mean() + 0.2 * dc[s_i].mean()
        s_val = 0.8 * ds[c_i].mean() + 0.2 * ds[s_i].mean()
        t_val = 0.8 * t1[c_i].mean() + 0.2 * t1[s_i].mean()
        l_val = 0.8 * lp[c_i].mean() + 0.2 * lp[s_i].mean()
        return c_val, s_val, t_val, l_val, bss(c_val, s_val, t_val)

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick_cl = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_list[c] for c in pick_cl])
        va = _agg(dc_a, ds_a, t1_a, lp_a, idx)
        vb = _agg(dc_b, ds_b, t1_b, lp_b, idx)
        diffs.append([b - a for a, b in zip(va, vb)])
    arr = np.array(diffs)
    names = ["dino_c", "dino_s", "csd_top1", "lpips", "bss"]
    out = {
        k: {
            "mean_diff": float(arr[:, i].mean()),
            "ci95": [float(np.percentile(arr[:, i], 2.5)), float(np.percentile(arr[:, i], 97.5))],
        }
        for i, k in enumerate(names)
    }
    # Per-style breakdown (point diffs)
    styles = sorted({r["tgt_style"] for r in ra})
    per_style = {}
    for st in styles:
        m = np.array([r["tgt_style"] == st for r in ra], dtype=bool)
        per_style[st] = {
            "dino_c_diff": float((dc_b[m] - dc_a[m]).mean()),
            "dino_s_diff": float((ds_b[m] - ds_a[m]).mean()),
            "top1_diff": float((t1_b[m] - t1_a[m]).mean()),
            "lpips_diff": float((lp_b[m] - lp_a[m]).mean()),
        }
    out["per_style"] = per_style
    return out


def plot_fig1(curves: dict[str, list[dict]], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, pts in curves.items():
        pts = sorted(pts, key=lambda x: x["dino_c"])
        c = [p["dino_c"] for p in pts]
        b = [p["bss"] for p in pts]
        s = [p["dino_s"] for p in pts]
        t = [p["csd_top1"] * 100 for p in pts]
        axes[0].plot(c, b, marker="o", label=label)
        axes[1].plot(c, s, marker="o", label=f"{label} DINO-S")
    axes[0].axvline(0.6304, color="gray", linestyle="--", label="StyleGallery C=0.6304")
    axes[1].axvline(0.6304, color="gray", linestyle="--", label="StyleGallery C=0.6304")
    axes[1].axhline(0.580, color="red", linestyle=":", label="Target DINO-S=0.580")
    axes[0].set_xlabel("DINO-C (Content)")
    axes[0].set_ylabel("BSS")
    axes[0].set_title("Fig. 1a: BSS vs Content Frontier (All750)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("DINO-C (Content)")
    axes[1].set_ylabel("DINO-S (Style)")
    axes[1].set_title("Fig. 1b: Style vs Content Frontier (All750)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e-arm", default="E00_pixel4_frozen")
    ap.add_argument("--b-recipe-json", type=Path, default=Path("runs/p_2b_aligned_10h_20261212/schedule_search/best_recipe.json"))
    ap.add_argument("--p11-recipe-json", type=Path, default=Path("runs/p_temporal_dropout_8h_20261212/p11_infer_search/best_p11_recipe.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("runs/p_temporal_dropout_8h_20261212/validation"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--referee-batch", type=int, default=64)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = (ROOT / args.output_dir) if not args.output_dir.is_absolute() else args.output_dir
    if args.smoke:
        out_dir = ROOT / "runs/p4_val_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    b_recipe = read_json(ROOT / args.b_recipe_json) if (ROOT / args.b_recipe_json).is_file() else None
    p11_recipe = read_json(ROOT / args.p11_recipe_json) if (ROOT / args.p11_recipe_json).is_file() else b_recipe

    all_tasks = read_json(ROOT / "eval_protocol/tasks_750.json")["tasks"]
    eps_all = _eval_eps_750(len(all_tasks))
    id_to_idx = {t["task_id"]: i for i, t in enumerate(all_tasks)}

    if args.smoke:
        new_arms = [("P11", "P11_dc65_k8")]
        cal_tasks = stratified_subset(all_tasks, 5)
        steps_screen = [3500]
        knobs_cal = [0.90]
    else:
        new_arms = [
            ("P14", "P14_dc85_k8"),
            ("P15", "P15_dc_temporal_k8"),
            ("P16", "P16_dc50_k8"),
        ]
        cal_tasks = stratified_subset(all_tasks, 40)  # 200 tasks
        steps_screen = [2500, 3000, 3500]
        knobs_cal = [0.90, 1.00]

    eps_cal = torch.stack([eps_all[id_to_idx[t["task_id"]]] for t in cal_tasks])
    specs_cal = [("2b", k, apply_recipe(k, b_recipe)) for k in knobs_cal]

    # Stage 3: Checkpoint screening (2500 / 3000 / 3500) + reconstruct 1000/2000 for archive
    ckpt_sha = {}
    screen_results = {}
    best_step_for_arm = {}
    for label, p_arm in new_arms:
        if not args.smoke:
            for arch_s in (1000, 2000):
                try:
                    prepare_step_bundle(args.e_arm, p_arm, arch_s, out_dir / f"tmp_arch_{label}_{arch_s}")
                except Exception as exc:
                    print(f"[WARN] archive reconstruct {p_arm} s{arch_s}: {exc}")
        best_s, best_bss = 3500, -1.0
        for st in steps_screen:
            bdir = out_dir / f"bundle_{label}_s{st}"
            ckpt_p = prepare_step_bundle(args.e_arm, p_arm, st, bdir)
            ckpt_sha[f"{label}_s{st}"] = {"path": str(ckpt_p), "sha256": sha256_file(ckpt_p)}
            pipe = make_optimized_pipeline(bundle_dir=bdir, device="cuda:0", load_pcore=True, compile_mode="")
            sc = load_cached_sources(pipe, cal_tasks, args.batch_size)
            res = eval_arm_grid(pipe, f"{label}_st{st}", cal_tasks, sc, eps_cal, specs_cal,
                                out_dir / "stage3_ckpt_screen", args.batch_size, args.referee_batch)
            screen_results.update(res)
            pk = max(v["all"]["bss"] for v in res.values())
            if pk > best_bss:
                best_bss, best_s = pk, st
            del pipe, sc
            torch.cuda.empty_cache()
        best_step_for_arm[label] = {"best_step": best_s, "peak_bss_200": best_bss, "p_arm": p_arm}

    champ_label = max(best_step_for_arm, key=lambda k: best_step_for_arm[k]["peak_bss_200"])
    champ_arm = best_step_for_arm[champ_label]["p_arm"]
    champ_step = best_step_for_arm[champ_label]["best_step"]

    # Cond diag summary from training logs
    cond_diag = {}
    for label, p_arm in new_arms:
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
        knobs_7 = [0.75, 0.80, 0.85, 0.90, 1.00, 1.25, 1.50]
        knobs_15 = [0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.50]

        eval_jobs = [
            ("P00_paper", "P00_b64_frozen", None, [("2b", k, apply_recipe(k, None)) for k in knobs_7], None),
            ("P11_Bmul110", "P11_dc65_k8", None, [("2b", k, apply_recipe(k, b_recipe)) for k in knobs_7], None),
            ("P11_newSched", "P11_dc65_k8", None, [("2b", k, apply_recipe(k, p11_recipe)) for k in knobs_7], None),
            (f"{champ_label}_Bmul110", champ_arm, champ_step, [("2b", k, apply_recipe(k, b_recipe)) for k in knobs_7], None),
            (f"{champ_label}_newSched", champ_arm, champ_step,
             [("2b", k, apply_recipe(k, p11_recipe)) for k in knobs_15] +
             [("4b", k, apply_recipe(k, p11_recipe)) for k in (1.00, 1.25, 1.35)], None),
        ]

        curves_for_plot = {}
        for tag, p_arm, st_ov, specs, _ in eval_jobs:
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
            pts_2b = [v["all"] for v in res.values() if v["cfg_mode"] == "2b"]
            curves_for_plot[tag] = pts_2b
            iso_table[tag] = interp_at_c(pts_2b, 0.6304)
            del pipe, sc_full
            torch.cuda.empty_cache()

        plot_fig1(curves_for_plot, out_dir / "fig1_pareto_frontier.png")

        # 10,000-resample Source-Cluster Paired Bootstrap
        champ_tag = f"{champ_label}_newSched"
        for s_kn in (0.90, 1.00):
            sk = f"{round(s_kn * 100):03d}"
            e_p00 = out_dir / "all750/measured" / f"P00_paper_2b_s{sk}" / "eval.json"
            e_p11 = out_dir / "all750/measured" / f"P11_Bmul110_2b_s{sk}" / "eval.json"
            e_ch = out_dir / "all750/measured" / f"{champ_tag}_2b_s{sk}" / "eval.json"
            if e_p00.is_file() and e_ch.is_file():
                bootstrap[f"{champ_tag}_vs_P00_s{sk}"] = cluster_paired_bootstrap_10k(e_p00, e_ch, n_boot=10000)
            if e_p11.is_file() and e_ch.is_file():
                bootstrap[f"{champ_tag}_vs_P11_s{sk}"] = cluster_paired_bootstrap_10k(e_p11, e_ch, n_boot=10000)

        # Holdout-750 on P00_paper, P11_newSched, Champ_newSched
        for tag, bname, rec in [
            ("P00_paper", "bundle_all750_P00_paper", None),
            ("P11_newSched", "bundle_all750_P11_newSched", p11_recipe),
            (champ_tag, f"bundle_all750_{champ_tag}", p11_recipe),
        ]:
            pipe = make_optimized_pipeline(bundle_dir=out_dir / bname, device="cuda:0", load_pcore=True, compile_mode="")
            holdout_results[tag] = run_holdout_2b(pipe, tag, [0.90, 1.00], rec, out_dir, task_limit=750)
            del pipe
            torch.cuda.empty_cache()

    save_json(out_dir / "checkpoint_sha256.json", ckpt_sha)
    save_json(out_dir / "p4_validation_summary.json", {
        "b_recipe": b_recipe, "p11_recipe": p11_recipe,
        "best_step_for_arm": best_step_for_arm, "champion": {"label": champ_label, "arm": champ_arm, "step": champ_step},
        "cond_diag": cond_diag, "screen_results": screen_results,
        "full_results": full_results, "iso_c6304": iso_table,
        "bootstrap_10k": bootstrap, "holdout": holdout_results,
    })

    if full_results:
        with (out_dir / "p4_all750.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["arm", "cfg_mode", "s", "dino_c", "dino_s", "csd_top1", "lpips", "bss"])
            for v in sorted(full_results.values(), key=lambda x: (x["arm"], x["cfg_mode"], x["s"])):
                a = v["all"]
                w.writerow([v["arm"], v["cfg_mode"], f"{v['s']:.2f}", f"{a['dino_c']:.6f}",
                            f"{a['dino_s']:.6f}", f"{a['csd_top1']:.6f}", f"{a['lpips']:.6f}", f"{a['bss']:.6f}"])

    lines = ["# WEAVE Round-4 (8h Temporal Dropout & P-Core) Final Report\n",
             f"**Champion**: `{champ_label}` (`{champ_arm}`, step `{champ_step}`)\n"]
    lines.append("## Stage 3: Checkpoint Screening (200-task)\n| Arm_Step | s | C | S | Top-1 | BSS |")
    lines.append("|---|---|---|---|---|---|")
    for v in sorted(screen_results.values(), key=lambda x: (x["arm"], x["s"])):
        a = v["all"]
        lines.append(f"| {v['arm']} | {v['s']:.2f} | {a['dino_c']:.4f} | {a['dino_s']:.4f} | {a['csd_top1']*100:.2f}% | **{a['bss']:.4f}** |")
    if full_results:
        lines.append("\n## Stage 4: Full All750 Curves\n| Curve | Mode | s | C | S | Top-1 | LPIPS | BSS |")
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
    (out_dir / "P4_8H_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("P4 VALIDATION DONE ->", out_dir / "P4_8H_FINAL_REPORT.md")


if __name__ == "__main__":
    main()
