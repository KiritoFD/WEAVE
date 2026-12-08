"""Plot ICME Publication-Grade 1x3 Full-Spectrum Style-Content-Speed Pareto Frontier (Cross600, Zero-DINO).

Strictly enforces all 5 review requirements:
1. Canonical monotonic trajectory with 100% 1-to-1 point correspondence across panels (a), (b), and (c):
   - E-Core segment (teal diamond): s in {0.40, 0.60, 0.75} (1-NFE, 33.1 img/s cold RGB->RGB)
   - Short dashed handoff bridge: s=0.75 -> s=0.80
   - P-Core segment (vermilion circle): calibrated s in {0.80, 0.85, 0.93, 1.00, 1.25, 1.35, 1.50} (6-step, 18.2-18.5 img/s cold)
   - Standalone hollow teal diamond for E-Core (s=1.00, 1-NFE, 67.17% Top-1) without wiring into the P-Core curve.
   - Zero uncalibrated redundant legacy points (s060, old s075, old s085 removed).
2. Zero internal code jargon (no V32, S10, s085_c10, s075_cal, EC l075).
3. Zero text collisions via explicit per-point offsets and thin leader lines.
4. Complete stratified legend encoding marker shapes, line styles, and cold-start RGB->RGB speeds.
5. 1x3 horizontal tri-panel layout (width=7.1in for ICME two-column span) adding Panel (c):
   Cold-Start RGB->RGB Throughput (img/s, log scale) vs. Disentangled Style Accuracy (CSD Top-1).

Outputs:
  docs/archive/historical/versions/v32/figures/v32_nodino_pareto.{pdf,svg,png}
  icme2027/figures/fig1_prism_pareto.{pdf,svg,png}
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.eval.pareto import frontier_indices
from src.utils.runtime import REPO as ROOT, read_json

LEDGER_JSON = ROOT / "runs/v32_nodino/v32_final_ledger.json"
OUT_V32 = ROOT / "docs/archive/historical/versions/v32/figures"
OUT_ICME = ROOT / "icme2027/figures"

TEAL = "#0d9488"
TEAL_DARK = "#115e59"
VERMILION = "#e11d48"
VERMILION_DARK = "#881337"
HEAVY_PURPLE = "#7c3aed"
LIGHT_BLUE = "#0284c7"
SLATE_FRONT = "#64748b"
INK = "#0f172a"

# Canonical 1-to-1 trajectory specifications: (ledger_key, clean_knob_label, show_label, cold_ips, segment)
CANONICAL_TRAJECTORY = [
    ("ECore_NoDINO_l040", "0.40", True, 33.1, "ecore"),
    ("ECore_NoDINO_l060", "0.60", True, 33.1, "ecore"),
    ("ECore_NoDINO_l075", "0.75", True, 33.1, "ecore"),
    ("PCore_NoDINO_s075_cal_c10", "0.80", False, 18.2, "pcore"),
    ("PCore_NoDINO_s085_c10", "0.85", True, 18.2, "pcore"),
    ("PCore_NoDINO_s093_cal_c10", "0.93", False, 18.2, "pcore"),
    ("PCore_NoDINO_s100", "1.00", True, 18.2, "pcore"),
    ("PCore_NoDINO_s125", "1.25", True, 18.5, "pcore"),
    ("PCore_NoDINO_s135", "1.35", False, 18.5, "pcore"),
    ("PCore_NoDINO_s150", "1.50", True, 18.5, "pcore"),
]

STANDALONE_ECORE_MAX = ("ECore_NoDINO_l100", "E-Core (1.00)", 33.1)

# Stratified external baselines: (display_name, dino_c, dino_s, top1_pct, cold_sec, tier)
# Tier: "heavy" (>1B diffusion / foundation) vs "light" (conventional lightweight)
EXTERNAL_BASELINES = [
    ("StyleGallery (30.4s)", 0.6113, 0.5604, 52.50, 30.4, "heavy"),
    ("StyleShot (24.5s)", 0.3569, 0.5750, 92.60, 24.48, "heavy"),
    ("Seedream 4.5 (20.0s)", 0.7343, 0.3885, 37.30, 20.0, "heavy"),
    ("Qwen-Img-2.1T (16.1s)", 0.7016, 0.4660, 42.17, 16.07, "heavy"),
    ("StyleID (5.0s)", 0.3885, 0.5143, 73.20, 5.04, "heavy"),
    ("StyTr2 (3.0s)", 0.7023, 0.4074, 39.50, 3.04, "light"),
    ("AesPA-Net (1.8s)", 0.6075, 0.4661, 31.00, 1.84, "light"),
    ("SaMAM (1.4s)", 0.8239, 0.3832, 2.50, 1.41, "light"),
    ("CUT (0.4s)", 0.8435, 0.3755, 5.70, 0.40, "light"),
    ("Hist2Style (0.2s)", 0.9083, 0.3643, 12.00, 0.20, "light"),
]


def _load_canonical_points() -> tuple[list[dict], dict]:
    ledger = read_json(LEDGER_JSON)["spectrum"]
    traj = []
    for key, knob, show_lbl, ips, seg in CANONICAL_TRAJECTORY:
        m = ledger[key]
        traj.append({
            "key": key,
            "knob": knob,
            "show_lbl": show_lbl,
            "ips": ips,
            "seg": seg,
            "dc": float(m["dino_c"]),
            "ds": float(m["dino_s"]),
            "t1": float(m["csd_top1"]) * 100.0,
        })
    ek, elbl, eips = STANDALONE_ECORE_MAX
    em = ledger[ek]
    ec_max = {
        "key": ek,
        "lbl": elbl,
        "ips": eips,
        "dc": float(em["dino_c"]),
        "ds": float(em["dino_s"]),
        "t1": float(em["csd_top1"]) * 100.0,
    }
    return traj, ec_max


def _annotate(ax, text: str, xy: tuple[float, float], offset: tuple[float, float], ha: str = "left",
              color: str = INK, bold: bool = False, leader: bool = False, fontsize: float = 7.6) -> None:
    arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.65, shrinkA=0, shrinkB=3) if leader else None
    ax.annotate(
        text,
        xy=xy,
        xytext=offset,
        textcoords="offset points",
        ha=ha,
        va="center",
        fontsize=fontsize,
        color=color,
        fontweight="bold" if bold else "normal",
        arrowprops=arrow,
        zorder=8,
    )


def plot_v32_pareto() -> tuple[Path, Path]:
    traj, ec_max = _load_canonical_points()
    ec_pts = [p for p in traj if p["seg"] == "ecore"]
    pc_pts = [p for p in traj if p["seg"] == "pcore"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.2,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.2,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    # 1x3 horizontal tri-panel (width=14.2in at display scale -> 7.1in two-column print with >=7.8pt fonts)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.8, 4.35), dpi=240)

    # =========================================================================
    # Panel (a): Content (DINO-C) vs. Style Similarity (DINO-S)
    # =========================================================================
    ext_a = [(b[1], b[2]) for b in EXTERNAL_BASELINES]
    fa_idx = frontier_indices(ext_a)
    ax_a.plot(
        [EXTERNAL_BASELINES[i][1] for i in fa_idx],
        [EXTERNAL_BASELINES[i][2] for i in fa_idx],
        "--", color=SLATE_FRONT, lw=1.35, alpha=0.85, zorder=2,
    )

    # E-Core segment, dashed handoff, P-Core segment (thickened 25% for clear visual hierarchy)
    ax_a.plot([p["dc"] for p in ec_pts], [p["ds"] for p in ec_pts], "-", color=TEAL, lw=2.8, zorder=5)
    ax_a.plot([ec_pts[-1]["dc"], pc_pts[0]["dc"]], [ec_pts[-1]["ds"], pc_pts[0]["ds"]], ":", color="#64748b", lw=1.7, zorder=4)
    ax_a.plot([p["dc"] for p in pc_pts], [p["ds"] for p in pc_pts], "-", color=VERMILION, lw=2.9, zorder=5)

    ax_a.scatter([p["dc"] for p in ec_pts], [p["ds"] for p in ec_pts], marker="D", s=46, c=TEAL, edgecolors=TEAL_DARK, linewidths=1.0, zorder=6)
    ax_a.scatter([p["dc"] for p in pc_pts], [p["ds"] for p in pc_pts], marker="o", s=50, c=VERMILION, edgecolors=VERMILION_DARK, linewidths=1.0, zorder=6)
    # Standalone E-Core (s=1.00) hollow diamond
    ax_a.scatter([ec_max["dc"]], [ec_max["ds"]], marker="D", s=48, facecolors="none", edgecolors=TEAL_DARK, linewidths=1.6, zorder=6)
    _annotate(ax_a, "E-Core (1.00)", (ec_max["dc"], ec_max["ds"]), (-7, -4), ha="right", color=TEAL_DARK, leader=False, fontsize=7.2)

    off_a_ours = {
        "0.40": (5, 6, "left"),
        "0.75": (6, 5, "left"),
        "0.85": (7, 2, "left"),
        "1.00": (5, 7, "left"),
        "1.50": (6, 4, "left"),
    }
    for p in traj:
        if p["show_lbl"] and p["knob"] in off_a_ours:
            dx, dy, ha = off_a_ours[p["knob"]]
            col = TEAL_DARK if p["seg"] == "ecore" else VERMILION_DARK
            _annotate(ax_a, f"s={p['knob']}", (p["dc"], p["ds"]), (dx, dy), ha=ha, color=col, bold=(p["knob"] in ("0.75", "0.85", "1.50")), fontsize=7.5)

    off_a_ext = {
        "StyleGallery (30.4s)": (8, 5, "left", True),
        "StyleShot (24.5s)": (-5, -11, "right", False),
        "StyleID (5.0s)": (6, 0, "left", False),
        "AesPA-Net (1.8s)": (-7, 3, "right", False),
        "Qwen-Img-2.1T (16.1s)": (-8, -11, "right", True),
        "StyTr2 (3.0s)": (-7, 2, "right", False),
        "Seedream 4.5 (20.0s)": (-5, -12, "right", True),
        "SaMAM (1.4s)": (-5, 7, "right", False),
        "CUT (0.4s)": (5, 6, "left", False),
        "Hist2Style (0.2s)": (-5, -11, "right", False),
    }
    for name, dc, ds, _, _, tier in EXTERNAL_BASELINES:
        is_sg = name.startswith("StyleGallery")
        mk = "*" if is_sg else ("^" if tier == "heavy" else "s")
        sz = 145 if is_sg else (36 if tier == "heavy" else 28)
        col = HEAVY_PURPLE if is_sg else ("#8b7ec8" if tier == "heavy" else "#7aa3c7")
        ax_a.scatter([dc], [ds], marker=mk, s=sz, c=col, edgecolors=INK if is_sg else "#64748b", linewidths=0.8 if is_sg else 0.55, alpha=1.0 if is_sg else 0.65, zorder=7 if is_sg else 3)
        dx, dy, ha, ldr = off_a_ext[name]
        short_lbl = name if is_sg else name.split(" (")[0]
        _annotate(ax_a, short_lbl, (dc, ds), (dx, dy), ha=ha, color=HEAVY_PURPLE if is_sg else "#64748b", bold=is_sg, leader=ldr, fontsize=7.3 if is_sg else 6.8)

    ax_a.axvspan(0.65, 0.94, color="#f0fdfa", alpha=0.65, zorder=0)
    ax_a.axvline(0.65, color="#99f6e4", lw=0.9, ls="--", zorder=1)
    ax_a.text(0.928, 0.614, "CLEAVE High-Content Frontier", ha="right", va="top", fontsize=7.1, fontweight="bold", color=TEAL_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec="#99f6e4", lw=0.7), zorder=6)
    ax_a.set_xlim(0.24, 0.94)
    ax_a.set_ylim(0.34, 0.625)
    ax_a.set_xlabel("DINO-C (Content Preservation) ↑", fontweight="bold")
    ax_a.set_ylabel("DINO-S (Style Similarity) ↑", fontweight="bold")
    ax_a.set_title("(a) Full-Spectrum Quality Control", fontweight="bold")
    ax_a.grid(True, linestyle=":", alpha=0.45)

    # =========================================================================
    # Panel (b): Content (DINO-C) vs. Disentangled Style Accuracy (CSD Top-1)
    # =========================================================================
    ext_b = [(b[1], b[3]) for b in EXTERNAL_BASELINES]
    fb_idx = frontier_indices(ext_b)
    ax_b.plot(
        [EXTERNAL_BASELINES[i][1] for i in fb_idx],
        [EXTERNAL_BASELINES[i][3] for i in fb_idx],
        "--", color=SLATE_FRONT, lw=1.3, alpha=0.75, zorder=2,
    )

    ax_b.plot([p["dc"] for p in ec_pts], [p["t1"] for p in ec_pts], "-", color=TEAL, lw=2.8, zorder=5)
    ax_b.plot([ec_pts[-1]["dc"], pc_pts[0]["dc"]], [ec_pts[-1]["t1"], pc_pts[0]["t1"]], ":", color="#64748b", lw=1.7, zorder=4)
    ax_b.plot([p["dc"] for p in pc_pts], [p["t1"] for p in pc_pts], "-", color=VERMILION, lw=2.9, zorder=5)

    ax_b.scatter([p["dc"] for p in ec_pts], [p["t1"] for p in ec_pts], marker="D", s=46, c=TEAL, edgecolors=TEAL_DARK, linewidths=1.0, zorder=6)
    ax_b.scatter([p["dc"] for p in pc_pts], [p["t1"] for p in pc_pts], marker="o", s=50, c=VERMILION, edgecolors=VERMILION_DARK, linewidths=1.0, zorder=6)
    ax_b.scatter([ec_max["dc"]], [ec_max["t1"]], marker="D", s=48, facecolors="none", edgecolors=TEAL_DARK, linewidths=1.6, zorder=6)
    _annotate(ax_b, "E-Core (1.00)", (ec_max["dc"], ec_max["t1"]), (6, 7), ha="left", color=TEAL_DARK, leader=False, fontsize=7.2)

    off_b_ours = {
        "0.40": (6, 5, "left"),
        "0.75": (6, 5, "left"),
        "0.85": (7, 2, "left"),
        "1.00": (5, 7, "left"),
        "1.50": (5, 6, "left"),
    }
    for p in traj:
        if p["show_lbl"] and p["knob"] in off_b_ours:
            dx, dy, ha = off_b_ours[p["knob"]]
            col = TEAL_DARK if p["seg"] == "ecore" else VERMILION_DARK
            _annotate(ax_b, f"s={p['knob']}", (p["dc"], p["t1"]), (dx, dy), ha=ha, color=col, bold=(p["knob"] in ("0.75", "0.85", "1.50")), fontsize=7.5)

    off_b_ext = {
        "StyleGallery (30.4s)": (-10, -10, "right", True),
        "StyleShot (24.5s)": (7, 0, "left", False),
        "StyleID (5.0s)": (-7, -8, "right", False),
        "AesPA-Net (1.8s)": (-7, 0, "right", False),
        "Qwen-Img-2.1T (16.1s)": (-10, 3, "right", True),
        "StyTr2 (3.0s)": (-10, -7, "right", True),
        "Seedream 4.5 (20.0s)": (0, -15, "center", True),
        "SaMAM (1.4s)": (-7, 1, "right", False),
        "CUT (0.4s)": (6, 1, "left", False),
        "Hist2Style (0.2s)": (-6, 6, "right", False),
    }
    for name, dc, _, t1, _, tier in EXTERNAL_BASELINES:
        is_sg = name.startswith("StyleGallery")
        mk = "*" if is_sg else ("^" if tier == "heavy" else "s")
        sz = 145 if is_sg else (36 if tier == "heavy" else 28)
        col = HEAVY_PURPLE if is_sg else ("#8b7ec8" if tier == "heavy" else "#7aa3c7")
        ax_b.scatter([dc], [t1], marker=mk, s=sz, c=col, edgecolors=INK if is_sg else "#64748b", linewidths=0.8 if is_sg else 0.55, alpha=1.0 if is_sg else 0.65, zorder=7 if is_sg else 3)
        dx, dy, ha, ldr = off_b_ext[name]
        short_lbl = name if is_sg else name.split(" (")[0]
        _annotate(ax_b, short_lbl, (dc, t1), (dx, dy), ha=ha, color=HEAVY_PURPLE if is_sg else "#64748b", bold=is_sg, leader=ldr, fontsize=7.3 if is_sg else 6.8)

    ax_b.axvspan(0.65, 0.94, color="#f0fdfa", alpha=0.65, zorder=0)
    ax_b.axvline(0.65, color="#99f6e4", lw=0.9, ls="--", zorder=1)
    ax_b.text(0.928, 94.5, "CLEAVE High-Content Frontier", ha="right", va="top", fontsize=7.1, fontweight="bold", color=TEAL_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#f0fdfa", ec="#99f6e4", lw=0.7), zorder=6)
    ax_b.set_xlim(0.24, 0.94)
    ax_b.set_ylim(0.0, 98.0)
    ax_b.set_xlabel("DINO-C (Content Preservation) ↑", fontweight="bold")
    ax_b.set_ylabel("CSD Top-1 Accuracy (%) ↑", fontweight="bold")
    ax_b.set_title("(b) Stronger Style Specificity", fontweight="bold")
    ax_b.grid(True, linestyle=":", alpha=0.45)

    # =========================================================================
    # Panel (c): Cold-Start Throughput (img/s, log10) vs. CSD Top-1 (%)
    # =========================================================================
    ax_c.set_xscale("log")
    ax_c.plot([p["ips"] for p in ec_pts], [p["t1"] for p in ec_pts], "-", color=TEAL, lw=2.8, zorder=5)
    ax_c.plot([ec_pts[-1]["ips"], pc_pts[0]["ips"]], [ec_pts[-1]["t1"], pc_pts[0]["t1"]], ":", color="#64748b", lw=1.7, zorder=4)
    ax_c.plot([p["ips"] for p in pc_pts], [p["t1"] for p in pc_pts], "-", color=VERMILION, lw=2.9, zorder=5)

    ax_c.scatter([p["ips"] for p in ec_pts], [p["t1"] for p in ec_pts], marker="D", s=46, c=TEAL, edgecolors=TEAL_DARK, linewidths=1.0, zorder=6)
    ax_c.scatter([p["ips"] for p in pc_pts], [p["t1"] for p in pc_pts], marker="o", s=50, c=VERMILION, edgecolors=VERMILION_DARK, linewidths=1.0, zorder=6)
    ax_c.scatter([ec_max["ips"]], [ec_max["t1"]], marker="D", s=52, facecolors="none", edgecolors=TEAL_DARK, linewidths=1.7, zorder=6)

    # Concise key knots on Panel (c)
    _annotate(ax_c, "E-Core (1.00)\n67.2%", (ec_max["ips"], ec_max["t1"]), (6, 3), ha="left", color=TEAL_DARK, bold=True, leader=False, fontsize=7.2)
    _annotate(ax_c, "s=0.75 (45.2%)", (ec_pts[-1]["ips"], ec_pts[-1]["t1"]), (6, 1), ha="left", color=TEAL_DARK, leader=False, fontsize=7.1)

    p085 = next(p for p in pc_pts if p["knob"] == "0.85")
    p150 = next(p for p in pc_pts if p["knob"] == "1.50")
    _annotate(ax_c, "s=1.50 (80.2%)", (p150["ips"], p150["t1"]), (-8, 5), ha="right", color=VERMILION_DARK, bold=True, leader=False, fontsize=7.3)
    _annotate(ax_c, "s=0.85 (62.3%)", (p085["ips"], p085["t1"]), (-8, -7), ha="right", color=VERMILION_DARK, bold=True, leader=False, fontsize=7.3)

    off_c_ext = {
        "StyleGallery (30.4s)": (7, 4, "left", False),
        "StyleShot (24.5s)": (7, -2, "left", False),
        "Seedream 4.5 (20.0s)": (7, -6, "left", False),
        "Qwen-Img-2.1T (16.1s)": (7, 3, "left", False),
        "StyleID (5.0s)": (7, 0, "left", False),
        "StyTr2 (3.0s)": (7, 2, "left", False),
        "AesPA-Net (1.8s)": (7, -2, "left", False),
        "SaMAM (1.4s)": (-6, 4, "right", False),
        "CUT (0.4s)": (6, 2, "left", False),
        "Hist2Style (0.2s)": (-6, 5, "right", False),
    }
    for name, _, _, t1, sec, tier in EXTERNAL_BASELINES:
        ips = 1.0 / sec
        is_sg = name.startswith("StyleGallery")
        mk = "*" if is_sg else ("^" if tier == "heavy" else "s")
        sz = 145 if is_sg else (36 if tier == "heavy" else 28)
        col = HEAVY_PURPLE if is_sg else ("#8b7ec8" if tier == "heavy" else "#7aa3c7")
        ax_c.scatter([ips], [t1], marker=mk, s=sz, c=col, edgecolors=INK if is_sg else "#64748b", linewidths=0.8 if is_sg else 0.55, alpha=1.0 if is_sg else 0.65, zorder=7 if is_sg else 3)
        dx, dy, ha, ldr = off_c_ext[name]
        short_name = name.split(" (")[0]
        _annotate(ax_c, short_name, (ips, t1), (dx, dy), ha=ha, color=HEAVY_PURPLE if is_sg else "#64748b", bold=is_sg, leader=ldr, fontsize=7.3 if is_sg else 6.8)

    # Speedup annotation arrow from StyleGallery (0.033/s) to Ours (18.2-33.1/s)
    ax_c.annotate(
        "550x–1,000x faster\nCold RGB→RGB",
        xy=(16.5, 65.5),
        xytext=(0.42, 65.5),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=VERMILION_DARK,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fecdd3", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.4, shrinkA=4, shrinkB=4),
        zorder=7,
    )

    ax_c.axvspan(10.0, 240.0, color="#fff1f2", alpha=0.45, zorder=0)
    ax_c.axvline(10.0, color="#fecdd3", lw=0.9, ls="--", zorder=1)
    ax_c.text(215.0, 94.5, "Real-Time Cold Frontier\n(18.2–33.1 img/s)", ha="right", va="top", fontsize=7.1, fontweight="bold", color=VERMILION_DARK, bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#fecdd3", lw=0.7), zorder=6)
    ax_c.set_xlim(0.02, 240.0)
    ax_c.set_ylim(0.0, 98.0)
    ax_c.set_xlabel("Cold-Start RGB→RGB Throughput (img/s, log) ↑", fontweight="bold")
    ax_c.set_ylabel("CSD Top-1 Accuracy (%) ↑", fontweight="bold")
    ax_c.set_title("(c) Real-Time Performance at Scale", fontweight="bold")
    ax_c.grid(True, which="both", linestyle=":", alpha=0.45)

    # =========================================================================
    # Shared Stratified Top Legend
    # =========================================================================
    legend_handles = [
        Line2D([0], [0], color=TEAL, lw=2.2, marker="D", markersize=5.5, markerfacecolor=TEAL, markeredgecolor=TEAL_DARK,
               label="CLEAVE: E-Core (1-NFE, 33.1 img/s cold)"),
        Line2D([0], [0], color=VERMILION, lw=2.3, marker="o", markersize=6.0, markerfacecolor=VERMILION, markeredgecolor=VERMILION_DARK,
               label="CLEAVE: P-Core (6-step, 18.2 img/s cold)"),
        Line2D([0], [0], color="none", marker="D", markersize=6.0, markerfacecolor="none", markeredgecolor=TEAL_DARK, markeredgewidth=1.5,
               label="CLEAVE: E-Core (s=1.00, 1-NFE standalone)"),
        Line2D([0], [0], color="none", marker="*", markersize=9.5, markerfacecolor=HEAVY_PURPLE, markeredgecolor=INK,
               label="StyleGallery (30.4s, DINOv2-opt)"),
        Line2D([0], [0], color="none", marker="^", markersize=6.0, markerfacecolor=HEAVY_PURPLE, markeredgecolor=INK,
               label="Zero-Shot Heavy Baselines (>1B, 5–25s)"),
        Line2D([0], [0], color="none", marker="s", markersize=5.5, markerfacecolor=LIGHT_BLUE, markeredgecolor=INK,
               label="Lightweight Baselines (0.2–3.0s)"),
        Line2D([0], [0], color=SLATE_FRONT, lw=1.4, linestyle="--",
               label="External Pareto Frontier"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        fontsize=7.8,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        columnspacing=1.2,
        handletextpad=0.5,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.885))
    for out_d, stem in [(OUT_V32, "v32_nodino_pareto"), (OUT_ICME, "fig1_prism_pareto")]:
        out_d.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out_d / f"{stem}.{ext}", dpi=260 if ext == "png" else None)
    plt.close(fig)
    return OUT_V32 / "v32_nodino_pareto.svg", OUT_ICME / "fig1_prism_pareto.pdf"


if __name__ == "__main__":
    svg_p, pdf_p = plot_v32_pareto()
    print(f"Saved {svg_p} and {pdf_p}")
