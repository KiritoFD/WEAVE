#!/usr/bin/env python3
"""Build the anonymized HELIOS_Supplement/ directory and supplementary.zip from explicit whitelists."""
from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
ICME = ROOT / "icme2027"
SUPP_DIR = ICME / "HELIOS_Supplement"
ZIP_PATH = ICME / "supplementary.zip"
FRONTIER_JSON = ROOT / "docs/performance/data/paper_frontier_final.json"
ABLATION_CSV = ROOT / "docs/ablation/data/ablation_point_metrics_20261208.csv"

FORBIDDEN_STRINGS = [
    "C:\\Users", "C:/Users", "/root/", "Administrator", "127.0.0.1",
    "ssh ", "F:/", "G:\\WEAVE", "g:\\WEAVE", "I:\\Latent",
]


def _bss(dc: float, ds: float, t1_pct: float, s0: float = 0.411641, t0: float = 0.20) -> float:
    tn = (t1_pct / 100.0 - t0) / (1.0 - t0)
    return float(-0.2 * math.log((math.exp(-5.0 * dc) + math.exp(-20.0 * (ds - s0)) + math.exp(-5.0 * tn)) / 3.0))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_package() -> None:
    if SUPP_DIR.exists():
        shutil.rmtree(SUPP_DIR)
    for sub in ("video", "data", "figures", "methods", "scripts"):
        (SUPP_DIR / sub).mkdir(parents=True, exist_ok=True)

    frontier = json.loads(FRONTIER_JSON.read_text(encoding="utf-8"))

    # 1. Static whitelisted artifacts
    shutil.copy2(ICME / "supplementary.pdf", SUPP_DIR / "supplementary.pdf")
    demo_src = ICME / "supplementary/shanshui_demo.mp4"
    if not demo_src.exists():
        demo_src = ICME / "supplementary/demo_shanshui.mp4"
    shutil.copy2(demo_src, SUPP_DIR / "video/shanshui_demo.mp4")
    shutil.copy2(ROOT / "docs/presentation/figures/shanshui_comparison_1.png", SUPP_DIR / "figures/shanshui_examples_1.png")
    shutil.copy2(ROOT / "docs/presentation/figures/shanshui_comparison_2.png", SUPP_DIR / "figures/shanshui_examples_2.png")
    shutil.copy2(ICME / "figures/fig4_subtractive_all750.pdf", SUPP_DIR / "figures/subtractive_audit_all750.pdf")
    shutil.copy2(ICME / "figures/fig_s2_mechanism_visual.pdf", SUPP_DIR / "figures/mechanism_comparison.pdf")

    # 2. README.md
    (SUPP_DIR / "README.md").write_text(
        "# HELIOS Supplementary Package\n\n"
        "This anonymous archive accompanies the ICME 2027 submission for HELIOS.\n\n"
        "## Contents\n"
        "- `supplementary.pdf`: Sections S1--S8 (protocol, implementation, mechanistic studies, guidance ablations, generalization, reference-based extension, qualitative demo, and efficiency).\n"
        "- `video/shanshui_demo.mp4`: Interactive movement selection and continuous strength control in a running stylization studio.\n"
        "- `data/`: Structured CSV and JSON tables backing all main and supplementary results.\n"
        "- `figures/`: Shan-shui contact sheets, All750 subtractive audit, and aligned visual controls.\n"
        "- `methods/`: Anonymized training/inference configuration and reproducibility notes.\n"
        "- `scripts/reproduce_figures.py`: Self-contained script using relative paths to plot the frontier from `data/frontier_all750.csv`.\n",
        encoding="utf-8",
    )

    # 3. data/evaluation_protocol.json
    _write_json(SUPP_DIR / "data/evaluation_protocol.json", {
        "benchmark": "WikiArt All750 (512x512)",
        "movements": ["Early_Renaissance", "Impressionism", "Minimalism", "Rococo", "Ukiyo_e"],
        "splits": {"cross_movement": 600, "same_movement": 150, "total": 750},
        "aggregation": "0.8 * Cross600 + 0.2 * Same150",
        "bss_formula": "-0.2 * ln((exp(-5*C) + exp(-20*(S - S0)) + exp(-5*((T - T0)/(1 - T0)))) / 3)",
        "bss_constants": frontier["bss_constants"],
        "valid_samples": {"StyleShot": 745, "Seedream_4.5": 720, "others": 750},
        "bootstrap": "150 source-image clusters, 10,000 resamples (main comparisons) / 2,000 resamples (matched-C anchor)",
    })

    # 4. data/main_results.csv (synchronized with main Table 1)
    main_rows = []
    for b in frontier["baselines"]:
        sc = b["all750"]
        ips = b.get("ips")
        main_rows.append({
            "method": b["name"], "ref_conditioned": "No" if b["name"] == "CUT" else "Yes",
            "n": sc["n"], "dino_c": round(sc["dino_c"], 4), "dino_s": round(sc["dino_s"], 4),
            "csd_top1_pct": round(sc["csd_top1"], 2), "bss": round(sc["bss"], 4),
            "ms_img": round(1000.0 / ips, 1) if ips else "",
        })
    e00_pts = [
        ("HELIOS_E_l050", 0.8386, 0.4618, 45.73, 160.4),
        ("HELIOS_E_l075", 0.7706, 0.4965, 57.20, 160.4),
        ("HELIOS_E_l090", 0.7322, 0.5084, 62.93, 160.4),
    ]
    for name, dc, ds, t1, ms in e00_pts:
        main_rows.append({
            "method": name, "ref_conditioned": "No", "n": 750,
            "dino_c": dc, "dino_s": ds, "csd_top1_pct": t1,
            "bss": round(_bss(dc, ds, t1), 4), "ms_img": ms,
        })
    for curve_name, pts, ms in [
        ("P11_k1_2b", frontier["curves_90pts"]["P11_k1_2b"], 253.3),
        ("P00_k1_4b", frontier["curves_90pts"]["P00_k1_4b"], 334.5),
    ]:
        for p in pts:
            if (curve_name == "P11_k1_2b" and abs(p["s"] - 0.90) < 1e-6) or (curve_name == "P00_k1_4b" and abs(p["s"] - 1.35) < 1e-6):
                sc = p["all750"]
                main_rows.append({
                    "method": f"HELIOS_{curve_name}_s{p['s']:.2f}", "ref_conditioned": "No",
                    "n": 750, "dino_c": round(sc["dino_c"], 4), "dino_s": round(sc["dino_s"], 4),
                    "csd_top1_pct": round(sc["csd_top1"], 2), "bss": round(sc["bss"], 4), "ms_img": ms,
                })
    _write_csv(SUPP_DIR / "data/main_results.csv",
               ["method", "ref_conditioned", "n", "dino_c", "dino_s", "csd_top1_pct", "bss", "ms_img"], main_rows)

    # 5. data/frontier_all750.csv & data/cross600_same150.csv
    frontier_rows, split_rows = [], []
    for cname, pts in frontier["curves_90pts"].items():
        for p in pts:
            sc = p["all750"]
            frontier_rows.append({
                "curve": cname, "p_core": p["p_core"], "cfg": p["cfg"], "s": p["s"],
                "dino_c": round(sc["dino_c"], 6), "dino_s": round(sc["dino_s"], 6),
                "csd_top1_pct": round(sc["csd_top1"], 4), "lpips": round(sc["lpips"], 6),
                "clip_s": round(sc["clip_s"], 6), "bss": round(sc["bss"], 6),
            })
            for sp_name in ("cross600", "same150"):
                sp = p[sp_name]
                split_rows.append({
                    "curve": cname, "s": p["s"], "split": sp_name,
                    "dino_c": round(sp["dino_c"], 6), "dino_s": round(sp["dino_s"], 6),
                    "csd_top1_pct": round(sp["csd_top1"], 4), "lpips": round(sp["lpips"], 6),
                    "clip_s": round(sp["clip_s"], 6),
                })
    _write_csv(SUPP_DIR / "data/frontier_all750.csv",
               ["curve", "p_core", "cfg", "s", "dino_c", "dino_s", "csd_top1_pct", "lpips", "clip_s", "bss"], frontier_rows)
    _write_csv(SUPP_DIR / "data/cross600_same150.csv",
               ["curve", "s", "split", "dino_c", "dino_s", "csd_top1_pct", "lpips", "clip_s"], split_rows)

    # 6. data/holdout_results.csv (both P00 holdout_summary and P11 holdout)
    ho_rows = []
    if frontier.get("holdout_new") and "holdout_summary" in frontier["holdout_new"]:
        for tag, r in frontier["holdout_new"]["holdout_summary"].items():
            sc = r["all750"]
            s_val = 0.85 if "s085" in tag else (0.90 if "s090" in tag else 1.00)
            ho_rows.append({
                "model": tag, "s": s_val, "n": 750,
                "dino_c": round(sc["dino_c"], 4), "dino_s": round(sc["dino_s"], 4),
                "csd_top1_pct": round(sc["csd_top1"], 2), "bss": round(sc["bss"], 4),
            })
    if frontier.get("holdout_p11"):
        for tag, d in frontier["holdout_p11"].items():
            c, sm = d["cross"], d["same"]
            dc = c["dino_c"] * 0.8 + sm["dino_c"] * 0.2
            ds = c["dino_s"] * 0.8 + sm["dino_s"] * 0.2
            t1 = (c["csd_top1"] * 0.8 + sm["csd_top1"] * 0.2) * 100.0
            ho_rows.append({
                "model": tag, "s": 0.90 if "s090" in tag else 1.00, "n": 750,
                "dino_c": round(dc, 4), "dino_s": round(ds, 4),
                "csd_top1_pct": round(t1, 2), "bss": round(_bss(dc, ds, t1), 4),
            })
    _write_csv(SUPP_DIR / "data/holdout_results.csv",
               ["model", "s", "n", "dino_c", "dino_s", "csd_top1_pct", "bss"], ho_rows)

    # 7. data/guidance_ablation.csv
    g_rows = []
    for s_key, arms in frontier.get("p00_key_points", {}).items():
        for arm_name, sc in arms.items():
            g_rows.append({
                "s": int(s_key[1:]) / 100.0, "arm": arm_name,
                "dino_c": round(sc["dino_c"], 4), "dino_s": round(sc["dino_s"], 4),
                "csd_top1_pct": round(sc["csd_top1"], 2), "lpips": round(sc["lpips"], 4),
                "bss": round(sc["bss"], 4),
            })
    _write_csv(SUPP_DIR / "data/guidance_ablation.csv",
               ["s", "arm", "dino_c", "dino_s", "csd_top1_pct", "lpips", "bss"], g_rows)

    # 8. data/training_ablation.csv (sanitized 357-point historical split audit)
    if ABLATION_CSV.exists():
        shutil.copy2(ABLATION_CSV, SUPP_DIR / "data/training_ablation.csv")

    # 9. data/one_shot_extension.csv (verified V36 P+A3 Cross600/Same150 operating points)
    os_rows = [
        {"tau0": 0.00, "cross600_c": 0.5166, "cross600_s": 0.5016, "cross600_top1_pct": 56.17, "wrong_ctrl_pct": 4.17, "lpips": 0.6569, "same150_top1_pct": 82.67},
        {"tau0": 0.35, "cross600_c": 0.5624, "cross600_s": 0.5047, "cross600_top1_pct": 54.83, "wrong_ctrl_pct": 4.17, "lpips": 0.6323, "same150_top1_pct": 86.67},
        {"tau0": 0.50, "cross600_c": 0.6399, "cross600_s": 0.4836, "cross600_top1_pct": 43.83, "wrong_ctrl_pct": 4.33, "lpips": 0.5756, "same150_top1_pct": 90.00},
        {"tau0": 0.65, "cross600_c": 0.7535, "cross600_s": 0.4541, "cross600_top1_pct": 26.33, "wrong_ctrl_pct": 3.83, "lpips": 0.5072, "same150_top1_pct": 93.33},
        {"tau0": 0.80, "cross600_c": 0.8492, "cross600_s": 0.4156, "cross600_top1_pct": 14.17, "wrong_ctrl_pct": 2.50, "lpips": 0.4470, "same150_top1_pct": 96.00},
    ]
    _write_csv(SUPP_DIR / "data/one_shot_extension.csv",
               ["tau0", "cross600_c", "cross600_s", "cross600_top1_pct", "wrong_ctrl_pct", "lpips", "same150_top1_pct"], os_rows)

    # 10. data/efficiency_3060.csv & data/bootstrap_statistics.json
    eff_rows = []
    bench = frontier.get("rtx3060_bench", {})
    for group_key in ("e_only", "runs"):
        for r in bench.get(group_key, []):
            eff_rows.append({
                "bundle": r.get("bundle", "E00"), "cfg_mode": r.get("cfg_mode", "e_only"),
                "batch_size": r["batch_size"], "e2e_ms": round(r["e2e_p50_ms_img"], 2),
                "e2e_ips": round(r["e2e_ips"], 3), "peak_vram_gb": round(r.get("peak_vram_mb", 0.0) / 1024.0, 2),
            })
    _write_csv(SUPP_DIR / "data/efficiency_3060.csv",
               ["bundle", "cfg_mode", "batch_size", "e2e_ms", "e2e_ips", "peak_vram_gb"], eff_rows)

    # 10b. data/vlm_evaluation.csv (150 paired tasks, qwen3.8-flash blinded dual-axis)
    vlm_rows = [
        {"split": "Cross120", "axis": "Content", "hist2style_mean": 9.625, "hist2style_ci95": "[9.517,9.717]", "stylegallery_mean": 7.067, "stylegallery_ci95": "[6.558,7.567]", "helios_p11_s085_mean": 6.517, "helios_p11_s085_ci95": "[5.875,7.100]", "helios_minus_hist2style": -3.108, "helios_minus_stylegallery": -0.550},
        {"split": "Cross120", "axis": "Style",   "hist2style_mean": 2.575, "hist2style_ci95": "[2.258,2.917]", "stylegallery_mean": 4.450, "stylegallery_ci95": "[4.075,4.808]", "helios_p11_s085_mean": 4.117, "helios_p11_s085_ci95": "[3.558,4.717]", "helios_minus_hist2style": 1.542,  "helios_minus_stylegallery": -0.333},
        {"split": "Same30",   "axis": "Content", "hist2style_mean": 9.967, "hist2style_ci95": "[9.900,10.000]", "stylegallery_mean": 6.900, "stylegallery_ci95": "[5.800,7.900]", "helios_p11_s085_mean": 8.367, "helios_p11_s085_ci95": "[7.667,8.933]", "helios_minus_hist2style": -1.600, "helios_minus_stylegallery": 1.467},
        {"split": "Same30",   "axis": "Style",   "hist2style_mean": 6.367, "hist2style_ci95": "[5.133,7.533]", "stylegallery_mean": 6.233, "stylegallery_ci95": "[5.233,7.200]", "helios_p11_s085_mean": 6.667, "helios_p11_s085_ci95": "[5.800,7.467]", "helios_minus_hist2style": 0.300,  "helios_minus_stylegallery": 0.433},
        {"split": "All150",   "axis": "Content", "hist2style_mean": 9.693, "hist2style_ci95": "[9.607,9.773]", "stylegallery_mean": 7.033, "stylegallery_ci95": "[6.447,7.580]", "helios_p11_s085_mean": 6.887, "helios_p11_s085_ci95": "[6.287,7.420]", "helios_minus_hist2style": -2.807, "helios_minus_stylegallery": -0.147},
        {"split": "All150",   "axis": "Style",   "hist2style_mean": 3.333, "hist2style_ci95": "[2.987,3.680]", "stylegallery_mean": 4.807, "stylegallery_ci95": "[4.487,5.127]", "helios_p11_s085_mean": 4.627, "helios_p11_s085_ci95": "[4.140,5.160]", "helios_minus_hist2style": 1.293,  "helios_minus_stylegallery": -0.180},
    ]
    _write_csv(SUPP_DIR / "data/vlm_evaluation.csv",
               ["split", "axis", "hist2style_mean", "hist2style_ci95", "stylegallery_mean", "stylegallery_ci95",
                "helios_p11_s085_mean", "helios_p11_s085_ci95", "helios_minus_hist2style", "helios_minus_stylegallery"], vlm_rows)

    _write_json(SUPP_DIR / "data/bootstrap_statistics.json", {
        "matched_stylegallery": frontier["matched_stylegallery"],
        "holdout_paired_bootstrap": frontier.get("holdout_new", {}).get("paired_bootstrap", {}),
        "weights_sha256": frontier["weights_sha256"],
        "k8_bank_sha256": frontier["bank_definition"]["k8_bank_sha256"],
    })

    # 11. methods/ (anonymized)
    _write_json(SUPP_DIR / "methods/training_config.json", {
        "e_core": {"params_m": 11.13, "nfe": 1, "loss": "Huber + Haar + S10B-decoded VGG/ConvNeXt/RGB + 6-head ProjD"},
        "p_core_p11": {"params_m": 44.54, "updates": 3500, "batch_size": 64, "lr": 3e-4, "optimizer": "AdamW",
                       "ema_decay": 0.996, "instance_style_prob": 0.75, "k8_prototype_prob": 0.25,
                       "drop_content_prob": 0.65, "swd_policy": "first6", "y16_coefficient": 0.1},
        "p_core_p00": {"params_m": 44.54, "drop_content_prob": 0.30, "other_fields": "identical to p11"},
        "s10b_decoder": {"params_m": 10.66, "pruned_ratio": 0.785, "widths": [64, 128, 192, 256]},
    })
    _write_json(SUPP_DIR / "methods/inference_schedule.json", {
        "balanced_p11_i09_s090": {"cfg": "2b_nostruct", "bank": "K1_mean", "lam": 0.90, "tau0": 0.67, "w_mul": 1.20, "dpm_steps": 6, "p_evals": 14},
        "deep_redraw_p00_s135": {"cfg": "4b", "bank": "K1_mean", "s": 1.35, "dpm_steps": 6, "p_evals": 28},
        "bank_k1_definition": frontier["bank_definition"]["k1_implementation"],
    })
    (SUPP_DIR / "methods/reproducibility.md").write_text(
        "# Reproducibility Notes\n\n"
        "- All WikiArt evaluations use the frozen 750-task protocol (`data/evaluation_protocol.json`).\n"
        "- Asset integrity hashes are recorded in `data/bootstrap_statistics.json`.\n"
        "- Run `python scripts/reproduce_figures.py` inside this folder to regenerate the All750 frontier plot from `data/frontier_all750.csv`.\n",
        encoding="utf-8",
    )

    # 12. scripts/reproduce_figures.py (3-panel triptych using relative paths only)
    (SUPP_DIR / "scripts/reproduce_figures.py").write_text(
        "#!/usr/bin/env python3\n"
        "\"\"\"Reproduce the 3-panel All750 Pareto triptych from data/*.csv.\"\"\"\n"
        "import csv\n"
        "from pathlib import Path\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n\n"
        "HERE = Path(__file__).resolve().parents[1]\n"
        "rows = list(csv.DictReader((HERE / 'data/frontier_all750.csv').open(encoding='utf-8')))\n"
        "main = list(csv.DictReader((HERE / 'data/main_results.csv').open(encoding='utf-8')))\n"
        "fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))\n"
        "for curve, col in [('P11_k1_2b', '#059669'), ('P00_k1_4b', '#047857'), ('P00_k8_4b', '#94a3b8')]:\n"
        "    pts = sorted([r for r in rows if r['curve'] == curve], key=lambda x: float(x['s']))\n"
        "    axes[0].plot([float(r['dino_c']) for r in pts], [float(r['dino_s']) for r in pts], marker='o', ms=3.5, label=curve, color=col)\n"
        "    axes[1].plot([float(r['dino_c']) for r in pts], [float(r['csd_top1_pct']) for r in pts], marker='o', ms=3.5, label=curve, color=col)\n"
        "bases = [m for m in main if not m['method'].startswith('HELIOS_')]\n"
        "for m in bases:\n"
        "    axes[0].scatter(float(m['dino_c']), float(m['dino_s']), marker='s', s=25, color='#3f77aa')\n"
        "    axes[1].scatter(float(m['dino_c']), float(m['csd_top1_pct']), marker='s', s=25, color='#3f77aa')\n"
        "    if m['ms_img']:\n"
        "        axes[2].scatter(1000.0 / float(m['ms_img']), float(m['bss']), marker='s', s=25, color='#3f77aa')\n"
        "for h in [m for m in main if m['method'].startswith('HELIOS_')]:\n"
        "    axes[2].scatter(1000.0 / float(h['ms_img']), float(h['bss']), marker='o', s=45, color='#059669')\n"
        "axes[0].set(xlabel='DINO-C', ylabel='DINO-S', title='(a) Content vs Style')\n"
        "axes[1].set(xlabel='DINO-C', ylabel='CSD Top-1 (%)', title='(b) Content vs Specificity')\n"
        "axes[2].set(xlabel='Throughput (img/s, log)', ylabel='BSS', xscale='log', title='(c) BSS vs Speed')\n"
        "for ax in axes:\n"
        "    ax.grid(alpha=0.25)\n"
        "axes[0].legend(fontsize=7)\n"
        "fig.tight_layout()\n"
        "fig.savefig(HERE / 'figures/reproduced_frontier.png', dpi=200)\n"
        "print('Saved figures/reproduced_frontier.png')\n",
        encoding="utf-8",
    )

    # 13. Anonymity scan before zipping
    leaks = []
    for p in SUPP_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".csv", ".json", ".py", ".txt"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in FORBIDDEN_STRINGS:
                if bad in txt:
                    leaks.append((str(p.relative_to(SUPP_DIR)), bad))
    if leaks:
        raise RuntimeError(f"Anonymity leak detected: {leaks}")

    with ZipFile(ZIP_PATH, "w", ZIP_DEFLATED) as zf:
        for p in sorted(SUPP_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, f"HELIOS_Supplement/{p.relative_to(SUPP_DIR).as_posix()}")
    print(f"Packaged {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024*1024):.2f} MB), 0 anonymity leaks.")


if __name__ == "__main__":
    build_package()
