"""Plot V3 vs adopted HELIOS Pareto frontiers on All750 (DINO-C vs Top-1/BSS).

Baselines come from docs/performance/data/paper_frontier_final.json
(adopted E00 old_paper curve and P11 K1+2B curve). V3 points come from the
eval_test750 results JSON produced on the deployment host.

Usage:
    python tools/art_vae/plot_v3_pareto.py \
        --results <results_v3_test750.json> \
        --out-prefix docs/experiments/vae_helios/fig_v3_pareto
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _bss(dino_c: float, dino_s: float, top1_ratio: float) -> float:
    import math

    t_norm = (top1_ratio - 0.20) / 0.80
    terms = (math.exp(-5.0 * dino_c), math.exp(-20.0 * (dino_s - 0.411641)),
             math.exp(-5.0 * t_norm))
    return -0.2 * math.log(sum(terms) / 3.0)


def _interp_at_c(points: list[dict], c_target: float, key: str) -> float | None:
    pts = sorted((p["all750_dino_c"], p[key]) for p in points)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    if c_target < xs.min() or c_target > xs.max():
        return None
    return float(np.interp(c_target, xs, ys))


def _frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ordered = sorted(points, key=lambda p: (-p[0], -p[1]))
    front, best_y = [], float("-inf")
    for x, y in ordered:
        if y > best_y:
            front.append((x, y))
            best_y = y
    return sorted(front)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--v2-results", type=Path, default=None)
    ap.add_argument("--frontier-json", type=Path,
                    default=ROOT / "docs/performance/data/paper_frontier_final.json")
    ap.add_argument("--out-prefix", type=Path,
                    default=ROOT / "docs/experiments/vae_helios/fig_v3_pareto")
    args = ap.parse_args()

    frontier = json.loads(args.frontier_json.read_text(encoding="utf-8"))
    v3 = json.loads(args.results.read_text(encoding="utf-8"))["points"]

    curves: dict[str, tuple[list[dict], str, str]] = {}
    e_base = []
    for rec in frontier["old_paper"]["E"]:
        a = rec["all750"]
        e_base.append({"knob": rec["knob"], "all750_dino_c": a["dino_c"],
                       "all750_dino_s": a["dino_s"], "all750_csd_top1_pct": a["csd_top1"],
                       "all750_bss": a["bss"]})
    curves["Adopted E00 (E-only)"] = (e_base, "#6b7280", "o")
    p_base = []
    for rec in frontier["curves_90pts"]["P11_k1_2b"]:
        a = rec["all750"]
        p_base.append({"knob": f"s{rec['s']:.2f}", "all750_dino_c": a["dino_c"],
                       "all750_dino_s": a["dino_s"], "all750_csd_top1_pct": a["csd_top1"],
                       "all750_bss": a["bss"]})
    curves["Adopted E->P11 (K1+2B)"] = (p_base, "#111827", "s")
    curves["V3 E-only (dual-reg VAE)"] = (
        [p for p in v3 if p["mode"] == "E"], "#d97706", "o")
    curves["V3 E->P (dual-reg VAE)"] = (
        [p for p in v3 if p["mode"] == "P"], "#dc2626", "s")
    if args.v2_results is not None:
        v2 = json.loads(args.v2_results.read_text(encoding="utf-8"))["points"]
        curves["V2R E-only (corrected style-CE)"] = (
            [p for p in v2 if p["mode"] == "E"], "#0e7490", "o")
        curves["V2R E->P (corrected style-CE)"] = (
            [p for p in v2 if p["mode"] == "P"], "#2563eb", "s")
    for label, (pts, _, _) in curves.items():
        mapped = []
        for p in pts:
            if "all750" in p:
                a = p["all750"]
                mapped.append({"knob": str(p.get("strength", "")),
                               "all750_dino_c": a["dino_c"], "all750_dino_s": a["dino_s"],
                               "all750_csd_top1_pct": a["csd_top1_pct"],
                               "all750_bss": a["bss"]})
            else:
                mapped.append(p)
        curves[label] = (mapped, curves[label][1], curves[label][2])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=False)
    panels = ((axes[0], "all750_csd_top1_pct", "CSD Top-1 (%)  All750"),
              (axes[1], "all750_bss", "BSS  All750"))
    all_points = [(p["all750_dino_c"], p) for pts, _, _ in curves.values() for p in pts]
    for ax, ykey, ylabel in panels:
        for label, (pts, color, marker) in curves.items():
            xs = [p["all750_dino_c"] for p in pts]
            ys = [p[ykey] for p in pts]
            ax.plot(xs, ys, "-o", color=color, marker=marker, ms=5, lw=1.6,
                    label=label, zorder=3)
        front = _frontier([(p["all750_dino_c"], p[ykey]) for _, p in all_points
                           if ykey in p])
        fx = [q[0] for q in front]
        fy = [q[1] for q in front]
        ax.plot(fx, fy, color="#7c3aed", ls="--", lw=1.4, alpha=0.85,
                label="Combined frontier", zorder=2)
        if ykey == "all750_bss":
            for label, (pts, color, _) in curves.items():
                best = max(pts, key=lambda p: p["all750_bss"])
                ax.annotate(f"best {best['all750_bss']:.3f}",
                            (best["all750_dino_c"], best[ykey]),
                            textcoords="offset points", xytext=(6, 6), fontsize=8, color=color)
        ax.set_xlabel("DINO-C (content preservation)  All750 ->")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="best")
    axes[0].set_title("Style accuracy vs content")
    axes[1].set_title("BSS vs content")
    fig.suptitle("HELIOS Pareto: adopted A0/S10B vs V2/V3 VAE (Test750, All750)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = args.out_prefix.with_suffix(".png")
    svg = args.out_prefix.with_suffix(".svg")
    fig.savefig(png, dpi=300)
    fig.savefig(svg)
    print(f"wrote {png} and {svg}")

    c_target = 0.6304
    print(f"\nIso-content interpolation at DINO-C={c_target}:")
    for label, (pts, _, _) in curves.items():
        top1 = _interp_at_c(pts, c_target, "all750_csd_top1_pct")
        bss = _interp_at_c(pts, c_target, "all750_bss")
        best = max(pts, key=lambda p: p["all750_bss"])
        print(f"  {label:32s} Top1@c={top1 if top1 is None else round(top1, 2)} "
              f"BSS@c={bss if bss is None else round(bss, 4)} "
              f"bestBSS={best['all750_bss']:.4f} at knob={best['knob']} "
              f"C={best['all750_dino_c']:.4f} Top1={best['all750_csd_top1_pct']:.2f}%")


if __name__ == "__main__":
    main()
