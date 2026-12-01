"""Generate WEAVE V29 big.LITTLE 4-Quadrant High-PPI SVG + 300-DPI PNG Pareto Deliverables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from exp.v29_biglittle import OUT
from src.eval.pareto import frontier_indices
from src.utils.runtime import REPO


def _load_baselines() -> dict[str, dict]:
    t5 = json.loads((REPO / "runs/v28_baselines_top5_metrics.json").read_text(encoding="utf-8"))
    t5_ours = json.loads((REPO / "runs/v28_top5_pareto_metrics.json").read_text(encoding="utf-8"))
    clip_c = json.loads((OUT / "clip_c_cache/all_clip_c.json").read_text(encoding="utf-8"))
    qwen_sum = json.loads((REPO / "docs/v28/qwen_turbo_cross600_summary.json").read_text(encoding="utf-8"))["cross600"]["means"]

    lp = {}
    with open(REPO / "docs/performance/metrics.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("protocol") == "q2a_oracle_cross600" and r.get("dino_c"):
                lp[r["arm"]] = r

    # Canonical external literature + general-purpose baselines (Cross600)
    lit_map = [
        ("Hist2Style", "Hist2Style", "Hist2Style", "Hist2Style (0.2s)"),
        ("CUT", "cut", "cut", "CUT (0.4s)"),
        ("SaMAM", "samam", "samam", "SaMAM (1.4s)"),
        ("Seedream 4.5", "seedream", "seedream", "Seedream 4.5 (20s)"),
        ("StyTr2", "stytr2", "stytr2", "StyTr2 (3.0s)"),
        ("AesPA", "aespa", "aespa", "AesPA (1.8s)"),
        ("StyleGallery", "StyleGallery", "StyleGallery", "StyleGallery (30.4s)"),
        ("StyleID", "styleid", "styleid", "StyleID (5.0s)"),
        ("StyleShot", "styleshot", "styleshot", "StyleShot (24.5s)"),
    ]
    lit = []
    for csv_k, t5_k, cc_k, disp in lit_map:
        rc = lp[csv_k]
        rt = t5[t5_k]
        lit.append({
            "name": csv_k,
            "label": disp,
            "dc": float(rc["dino_c"]),
            "lpips": float(rc["lpips"]),
            "clip_c": float(clip_c[cc_k]),
            "ds": float(rc["dino_s"]),
            "t1": float(rc["target_top1"]) * 100.0,
            "t5": float(rt["dino_top5"]),
            "is_general": (csv_k == "Seedream 4.5"),
        })

    # Add Qwen-Image-2.1-Turbo (bnb4, 512px, RTX 3060) from Cross600 measured report
    lit.append({
        "name": "Qwen-Image-2.1-Turbo",
        "label": "Qwen-Img-2.1T (16.1s)",
        "dc": float(qwen_sum["dino_c"]),
        "lpips": float(qwen_sum["lpips"]),
        "clip_c": float(clip_c["Qwen-Image-2.1-Turbo"]),
        "ds": float(qwen_sum["dino_s"]),
        "t1": float(qwen_sum["target_top1"]) * 100.0,
        "t5": float(clip_c["qwen_dino_top5"]),
        "is_general": True,
    })

    weave_hist = []
    for csv_k, t5_k, cc_k, disp in [
        ("M0_prism1_l100", "V19_PRISM1", "PRISM-1", "WEAVE-1 (1-NFE)"),
        ("V20.A1_t4_patchswd", None, "PRISM-Pro+", "WEAVE-Pro+"),
        ("V20.D2_core_slf_bal", "V20_D2", "V20_D2", "WEAVE V20 D2"),
        ("V20.D1_core_slf_hiS", "V20_D1", "V20_D1", "WEAVE V20 D1"),
        ("T4Pk_wc10", "V22_Peak1500", "V22_Peak1500", "WEAVE Peak1500"),
    ]:
        rc = lp[csv_k]
        weave_hist.append({
            "name": disp,
            "dc": float(rc["dino_c"]),
            "lpips": float(rc["lpips"]),
            "clip_c": float(clip_c[cc_k]),
            "ds": float(rc["dino_s"]),
            "t1": float(rc["target_top1"]) * 100.0,
            "t5": (float(t5_ours[t5_k]["dino_top5"]) if t5_k else None),
        })
    return {"lit": lit, "weave_hist": weave_hist, "clip_c": clip_c}


def render_4quad_pareto(x_metric: str = "dino_c") -> tuple[Path, Path]:
    if x_metric not in ("dino_c", "lpips", "clip_c"):
        raise ValueError(f"Unsupported x_metric={x_metric!r}")
    is_lpips = x_metric == "lpips"
    is_clipc = x_metric == "clip_c"
    audit = json.loads((OUT / "phase4_final_audit.json").read_text(encoding="utf-8"))
    base = _load_baselines()
    lit = base["lit"]
    weave_hist = base["weave_hist"]
    clip_c = base["clip_c"]

    levels = ("s000", "s025", "s040", "s060", "s075", "s085", "s100", "s125", "s135", "s150")
    s_vals = [0.00, 0.25, 0.40, 0.60, 0.75, 0.85, 1.00, 1.25, 1.35, 1.50]

    def _enrich_v29(seed_key: str) -> list[dict]:
        rows = []
        for k in levels:
            d = dict(audit[seed_key]["levels"][k])
            ck = f"{seed_key}_{k}"
            d["clip_c"] = float(clip_c[ck]) if ck in clip_c else float(clip_c[f"seed0_{k}"])
            rows.append(d)
        return rows

    s0 = _enrich_v29("seed0")
    s1 = _enrich_v29("seed1")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 1.0,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    axis_desc = {
        "dino_c": "Single-Knob Full-Spectrum Pareto (DINO-C)",
        "lpips": "LPIPS Perceptual Content Axis",
        "clip_c": "CLIP-C Semantic Content Axis",
    }[x_metric]
    fig.suptitle(
        f"WEAVE V29 big.LITTLE (11.1M E-Core + 22.3M Q32-PCore + 10.7M S10B): {axis_desc} (s ∈ [0, 1.50])",
        fontsize=14, fontweight="bold", color="#0f172a", y=0.975,
    )

    c_ecore = "#0284c7"
    c_pcore = "#ea580c"
    c_seed1 = "#9a3412"
    c_lit = "#475569"
    c_gen = "#be185d"
    c_hist = "#7c3aed"
    x_key_lit = "lpips" if is_lpips else ("clip_c" if is_clipc else "dc")
    x_key_audit = "lpips" if is_lpips else ("clip_c" if is_clipc else "dino_c")

    def _plot_pareto_panel(ax, y_key: str, y_label: str, title: str, *, include_lit: bool = True, is_pct: bool = False):
        ax.set_facecolor("#f8fafc")
        ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.75, zorder=0)

        if include_lit:
            pts = [(b[x_key_lit], b[y_key]) for b in lit]
            fi = frontier_indices(pts, minimize_x=is_lpips)
            fx = [pts[i][0] for i in fi]
            fy = [pts[i][1] for i in fi]
            ax.plot(fx, fy, color=c_lit, linestyle="--", linewidth=1.6, alpha=0.8, zorder=2, label="Literature Pareto Front")
            for b in lit:
                is_gen = b["is_general"]
                mk = "D" if is_gen else "s"
                col = c_gen if is_gen else c_lit
                sz = 64 if is_gen else 44
                xv = b[x_key_lit]
                ax.scatter([xv], [b[y_key]], s=sz, marker=mk, color=col, edgecolor="#ffffff", linewidth=0.9, zorder=4)
                if is_lpips:
                    off_map = {
                        "StyleGallery": ((-7, -9, "right") if y_key != "t1" else (7, -4, "left")),
                        "StyleShot": ((6, -12, "left") if y_key != "t1" else (-6, 5, "right")),
                        "StyleID": ((-7, 5, "right") if y_key != "t1" else (-7, 6, "right")),
                        "StyTr2": ((7, -4, "left") if y_key != "t1" else (7, -3, "left")),
                        "Seedream 4.5": ((7, 4, "left") if y_key != "t1" else (7, -6, "left")),
                        "Qwen-Image-2.1-Turbo": ((7, 5, "left") if y_key != "t1" else (7, 4, "left")),
                        "SaMAM": ((-6, -10, "right") if y_key != "t1" else (-7, -4, "right")),
                        "CUT": ((7, -9, "left") if y_key != "t1" else (7, 4, "left")),
                        "Hist2Style": ((-6, -11, "right") if y_key != "t1" else (7, -8, "left")),
                        "AesPA": ((7, -4, "left") if y_key != "t1" else (7, -10, "left")),
                    }
                elif is_clipc:
                    off_map = {
                        "StyleGallery": ((7, -10, "left") if y_key != "t1" else (7, -5, "left")),
                        "StyleShot": ((-5, -13, "left") if y_key != "t1" else (7, -3, "left")),
                        "StyleID": ((6, -4, "left") if y_key != "t1" else (-6, -10, "right")),
                        "StyTr2": ((-7, 4, "right") if y_key != "t1" else (-7, -9, "right")),
                        "Seedream 4.5": ((-7, -9, "right") if y_key != "t1" else (-6, -12, "right")),
                        "Qwen-Image-2.1-Turbo": ((-7, -11, "right") if y_key != "t1" else (-7, 4, "right")),
                        "SaMAM": ((6, 4, "left") if y_key != "t1" else (6, -4, "left")),
                        "CUT": ((-5, -10, "right") if y_key != "t1" else (-6, 5, "right")),
                        "Hist2Style": ((6, -8, "left") if y_key != "t1" else (6, 5, "left")),
                        "AesPA": ((-7, 5, "right") if y_key != "t1" else (6, -6, "left")),
                    }
                else:
                    off_map = {
                        "StyleGallery": ((8, -4, "left") if y_key != "t1" else (-8, -11, "right")),
                        "StyleShot": ((-6, -12, "right") if y_key != "t1" else (8, -4, "left")),
                        "StyleID": ((6, -4, "left") if y_key != "t1" else (-8, -2, "right")),
                        "StyTr2": ((-7, -11, "right") if y_key != "t1" else (-8, -10, "right")),
                        "Seedream 4.5": ((-7, -12, "right") if y_key != "t1" else (-14, -20, "center")),
                        "Qwen-Image-2.1-Turbo": ((-6, 9, "right") if y_key != "t1" else (-8, 1, "right")),
                        "SaMAM": ((-6, -12, "right") if y_key != "t1" else (-7, -3, "right")),
                        "CUT": ((2, 8, "left") if y_key != "t1" else (6, 6, "left")),
                        "Hist2Style": ((-7, -10, "right") if y_key != "t1" else (6, 5, "left")),
                        "AesPA": ((-7, 2, "right") if y_key != "t1" else (-6, -10, "right")),
                    }
                dx, dy, ha = off_map.get(b["name"], (6, 4, "left"))
                ax.annotate(b["label"], (xv, b[y_key]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7.4, color=col, fontweight=("bold" if is_gen else "normal"), ha=ha, zorder=5)

        if is_lpips:
            hist_off = {
                "WEAVE V20 D1": ((-7, 13, "right") if y_key != "t1" else (7, 4, "left")),
                "WEAVE V20 D2": ((-7, 2, "right") if y_key != "t1" else (7, -9, "left")),
                "WEAVE Peak1500": ((7, -2, "left") if y_key != "t1" else (7, -4, "left")),
                "WEAVE-1 (1-NFE)": ((6, -8, "left") if y_key != "t1" else (-7, -10, "right")),
                "WEAVE-Pro+": ((6, -10, "left") if y_key != "t1" else (-7, 6, "right")),
            }
        elif is_clipc:
            hist_off = {
                "WEAVE V20 D1": ((6, 10, "left") if y_key != "t1" else (-7, 3, "right")),
                "WEAVE V20 D2": ((7, 2, "left") if y_key != "t1" else (-7, -5, "right")),
                "WEAVE Peak1500": ((-7, 3, "right") if y_key != "t1" else (-6, -9, "right")),
                "WEAVE-1 (1-NFE)": ((-7, -3, "right") if y_key != "t1" else (7, -4, "left")),
                "WEAVE-Pro+": ((-4, 11, "right") if y_key != "t1" else (7, 5, "left")),
            }
        else:
            hist_off = {
                "WEAVE V20 D1": ((6, 13, "left") if y_key != "t1" else (7, 4, "left")),
                "WEAVE V20 D2": ((6, 6, "left") if y_key != "t1" else (8, -4, "left")),
                "WEAVE Peak1500": ((-8, -14, "right") if y_key != "t1" else (-6, -14, "right")),
                "WEAVE-1 (1-NFE)": ((2, -16, "left") if y_key != "t1" else (7, 4, "left")),
                "WEAVE-Pro+": ((-6, -12, "right") if y_key != "t1" else (7, 5, "left")),
            }
        for p in weave_hist:
            yv = p[y_key]
            if yv is None:
                continue
            xv = p[x_key_lit]
            ax.scatter([xv], [yv], s=54, marker="^", color=c_hist, edgecolor="#ffffff", linewidth=0.9, zorder=4)
            dx, dy, ha = hist_off.get(p["name"], (6, 4, "left"))
            ax.annotate(p["name"], (xv, yv), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.3, color=c_hist, ha=ha, zorder=5)

        def _ymul(r):
            if y_key == "ds":
                return r["dino_s"]
            if y_key == "t5":
                return r["dino_s_top5"]
            return r["csd_top1"] * 100.0

        x0 = [r[x_key_audit] for r in s0]
        y0 = [_ymul(r) for r in s0]
        x1 = [r[x_key_audit] for r in s1]
        y1 = [_ymul(r) for r in s1]

        ax.plot(x0[:4], y0[:4], color=c_ecore, linewidth=2.6, zorder=6)
        ax.plot(x0[3:5], y0[3:5], color="#94a3b8", linewidth=1.6, linestyle=":", zorder=5)
        ax.plot(x0[4:], y0[4:], color=c_pcore, linewidth=2.8, zorder=7)
        ax.plot(x1[4:], y1[4:], color=c_seed1, linewidth=1.5, linestyle="-.", alpha=0.85, zorder=6)

        ax.scatter(x0[:4], y0[:4], s=52, marker="o", color=c_ecore, edgecolor="#ffffff", linewidth=1.0, zorder=8)
        ax.scatter(x0[4:], y0[4:], s=66, marker="o", color=c_pcore, edgecolor="#ffffff", linewidth=1.0, zorder=9)
        ax.scatter(x1[4:], y1[4:], s=32, marker="x", color=c_seed1, linewidth=1.3, zorder=8)

        if is_lpips:
            tag_offsets = {
                0: ("s=0.00", (6, 4), "left"),
                2: ("0.40", ((-5, 7) if y_key != "t1" else (-6, 5)), ("right" if y_key == "t1" else "left")),
                3: ("s=0.60", (-6, 6), "right"),
                4: ("0.75", (-6, -12), "right"),
                5: ("0.85", ((6, -12) if y_key != "t1" else (7, 5)), "left"),
                6: ("s=1.00", ((7, -13) if y_key != "t1" else (-7, 6)), ("left" if y_key != "t1" else "right")),
                7: ("s=1.25", ((6, 6) if y_key != "t1" else (-7, 6)), ("left" if y_key != "t1" else "right")),
                9: ("s=1.50", (-6, 7), "right"),
            }
        elif is_clipc:
            tag_offsets = {
                0: ("s=0.00", (5, 5), "left"),
                2: ("0.40", (6, 5), "left"),
                3: ("s=0.60", (-6, 6), "right"),
                4: ("0.75", ((-6, -12) if y_key != "t1" else (6, 5)), ("right" if y_key != "t1" else "left")),
                5: ("0.85", ((6, -12) if y_key != "t1" else (6, 5)), "left"),
                6: ("s=1.00", ((-6, -14) if y_key != "t1" else (6, 6)), ("right" if y_key != "t1" else "left")),
                7: ("s=1.25", ((-6, 8) if y_key != "t1" else (-6, 7)), "right"),
                9: ("s=1.50", (-5, 6), "left"),
            }
        else:
            tag_offsets = {
                0: ("s=0.00", (6, 4), "left"),
                2: ("0.40", ((6, 8) if y_key != "t1" else (6, 5)), "left"),
                3: ("s=0.60", (6, 6), "left"),
                4: ("0.75", ((-7, -12) if y_key != "t1" else (-7, -11)), "right"),
                5: ("s=0.85", ((-7, -10) if y_key != "t1" else (-6, 8)), "right"),
                6: ("s=1.00", ((-7, -12) if y_key != "t1" else (6, 8)), ("right" if y_key != "t1" else "left")),
                7: ("s=1.25", ((5, 9) if y_key != "t1" else (4, 12)), "left"),
                9: ("s=1.50", (-6, 5), "right"),
            }
        for idx, (lbl, (dx, dy), ha) in tag_offsets.items():
            col = c_ecore if idx < 4 else "#9a3412"
            ax.annotate(lbl, (x0[idx], y0[idx]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.6, fontweight="bold", color=col, ha=ha, zorder=10)

        if is_lpips:
            ax.set_xlabel("Perceptual Distance: LPIPS  (← lower = better perceptual content fidelity)")
            ax.set_xlim(0.04, 0.92)
        elif is_clipc:
            ax.set_xlabel("Semantic Content Preservation: CLIP-C  (higher = stronger semantic retention →)")
            ax.set_xlim(0.56, 1.02)
        else:
            ax.set_xlabel("Content Preservation: DINO-C  (higher = stronger structure retention →)")
            ax.set_xlim(0.24, 1.05)
        ax.set_ylabel(y_label)
        ax.set_title(title)
        if is_pct:
            ax.set_ylim(-3, 102)

    x_title_tag = "LPIPS" if is_lpips else ("CLIP-C" if is_clipc else "DINO-C")
    _plot_pareto_panel(axes[0, 0], "ds", "Style Similarity: DINO-S  (↑)",
                       f"Q1. Content ({x_title_tag}) vs Style Fidelity (DINO-S)", is_pct=False)
    axes[0, 0].set_ylim(0.32, 0.665)

    _plot_pareto_panel(axes[0, 1], "t1", "Target School Accuracy: CSD Top-1 (%)  (↑)",
                       f"Q2. Content ({x_title_tag}) vs CSD Target Top-1 (%)", is_pct=True)
    # Note Q2 counterfactual controls have exact measured DINO-C / LPIPS (and reference lines for CLIP-C where s100/s150 align)
    if not is_clipc:
        w_keys = [wk for wk in ("s085_wrong", "s100_wrong", "s150_wrong") if wk in audit["seed0"]["levels"]]
        axes[0, 1].scatter(
            [audit["seed0"]["levels"][wk][x_key_audit] for wk in w_keys],
            [audit["seed0"]["levels"][wk]["csd_top1"] * 100.0 for wk in w_keys],
            s=55, marker="v", color="#dc2626", zorder=8,
        )
        w_txt = " | ".join(
            f"s={int(wk[1:4])/100:.2f}: {audit['seed0']['levels'][wk]['csd_top1']*100:.2f}%"
            for wk in w_keys
        )
        axes[0, 1].annotate(
            f"Wrong-Target Control:\n{w_txt}",
            (audit["seed0"]["levels"][w_keys[0]][x_key_audit], audit["seed0"]["levels"][w_keys[0]]["csd_top1"] * 100.0),
            xytext=((0.08, 72) if is_lpips else (0.43, 12)), fontsize=7.6, color="#991b1b", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fee2e2", ec="#ef4444", lw=0.8),
        )

    _plot_pareto_panel(axes[1, 0], "t5", "Reference Distribution Alignment: DINO-S Top-5 Mean  (↑)",
                       f"Q3. Content ({x_title_tag}) vs DINO-S Top-5 Mean (Zero Cherry-Picking)", is_pct=False)
    axes[1, 0].set_ylim(0.30, 0.60)

    # Quadrant 4: Unified Knob s trajectory
    ax4 = axes[1, 1]
    ax4.set_facecolor("#f8fafc")
    ax4.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.75, zorder=0)
    ax4.axvspan(-0.04, 0.60, color="#e0f2fe", alpha=0.55, zorder=0)
    ax4.axvspan(0.60, 1.54, color="#ffedd5", alpha=0.55, zorder=0)
    ax4.axvline(0.60, color="#64748b", linestyle=":", linewidth=1.4, zorder=2)

    t1_0 = [r["csd_top1"] * 100.0 for r in s0]
    t1_1 = [r["csd_top1"] * 100.0 for r in s1]
    same_0 = [r["same150_top1"] * 100.0 for r in s0]
    c_0 = [r[x_key_audit] * 100.0 for r in s0]
    c_label = {"lpips": "LPIPS × 100 (↓ better)", "clip_c": "CLIP-C × 100", "dino_c": "DINO-C × 100"}[x_metric]

    ax4.fill_between(s_vals, [min(a, b) for a, b in zip(t1_0, t1_1)], [max(a, b) for a, b in zip(t1_0, t1_1)],
                     color=c_pcore, alpha=0.18, zorder=3)
    ax4.plot(s_vals, t1_0, marker="o", color=c_pcore, linewidth=2.5, zorder=5, label="CSD Top-1 % (seed0)")
    ax4.plot(s_vals, t1_1, marker="x", color=c_seed1, linestyle="--", linewidth=1.4, zorder=4, label="CSD Top-1 % (seed1)")
    ax4.plot(s_vals, same_0, marker="^", color="#16a34a", linewidth=2.0, zorder=5, label="Same150 Blind Retention % (No Bypass)")
    ax4.plot(s_vals, c_0, marker="s", color=c_ecore, linewidth=2.0, linestyle="-.", zorder=5, label=c_label)

    e_x, e_y, e_va, e_fs = (-0.01, 25, "bottom", 6.5)
    ax4.text(e_x, e_y, "E-Core (1-NFE, 11.1M)\n4090 b16: 77.1 img/s (12.97ms)\ns=0 Δz max_abs = 0.0",
             ha="left", va=e_va, fontsize=e_fs, color="#0369a1", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="#38bdf8", alpha=0.95))
    ax4.text(1.07, 10, "P-Core (6-step DPM-2M, 22.3M)\nCoupled draft λ_draft(s∈(0.60,1.0])\n4090 b16: 27.0 img/s (37.05ms)",
             ha="center", fontsize=7.6, color="#9a3412", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.30", fc="#ffffff", ec="#fb923c", alpha=0.95))
    ax4.set_xlabel("Single Exposed Control Knob  s ∈ [0, 1.50]")
    ax4.set_ylabel("Percentage / Scaled Metric (0–100)")
    ax4.set_title("Q4. Unified Single-Knob Scaling, Dual-Seed Variance & Speed Regime")
    ax4.set_xlim(-0.04, 1.54)
    ax4.set_ylim(-2, 104)
    leg_loc = ("upper left", (0.01, 0.87)) if is_lpips else ("center left", (0.01, 0.56))
    ax4.legend(loc=leg_loc[0], bbox_to_anchor=leg_loc[1], fontsize=7.6, framealpha=0.95)

    handles = [
        Line2D([0], [0], color=c_ecore, lw=2.6, marker="o", label="WEAVE V29 E-Core s∈[0,0.60] (1-NFE, 77.1 img/s)"),
        Line2D([0], [0], color=c_pcore, lw=2.8, marker="o", label="WEAVE V29 P-Core seed0 s∈(0.60,1.50] (DPM-2M-6, 27.0 img/s)"),
        Line2D([0], [0], color=c_seed1, lw=1.5, ls="-.", marker="x", label="WEAVE V29 P-Core seed1 (Dual-Seed Repro)"),
        Line2D([0], [0], color=c_lit, lw=1.6, ls="--", marker="s", label="External Literature Pareto Front"),
        Line2D([0], [0], color=c_gen, lw=0, marker="D", markersize=7, label="General Models (Seedream 4.5 & Qwen-Img-2.1T)"),
        Line2D([0], [0], color=c_hist, lw=0, marker="^", markersize=7, label="WEAVE Historic Anchors (V19–V22)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=3, fontsize=8.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.865, bottom=0.065, hspace=0.25, wspace=0.18)

    suffix = f"_{x_metric}" if x_metric != "dino_c" else ""
    svg_p = OUT / f"v29_biglittle_4quadrant_pareto{suffix}.svg"
    png_p = OUT / f"v29_biglittle_4quadrant_pareto{suffix}_300dpi.png"
    fig.savefig(svg_p, format="svg")
    fig.savefig(png_p, format="png", dpi=300)
    plt.close(fig)
    return svg_p, png_p


def main() -> None:
    ap = argparse.ArgumentParser(description="Render WEAVE V29 big.LITTLE 4-quadrant Pareto chart.")
    ap.add_argument("--x-metric", choices=("dino_c", "lpips", "clip_c", "all"), default="all")
    args = ap.parse_args()
    targets = ("dino_c", "lpips", "clip_c") if args.x_metric == "all" else (args.x_metric,)
    for xm in targets:
        svg_p, png_p = render_4quad_pareto(xm)
        print(f"Saved {svg_p} & {png_p}")


if __name__ == "__main__":
    main()
