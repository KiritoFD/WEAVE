"""Generate clean 1x3 Paper-Style Pareto Triptych (SVG/PNG + Interactive HTML) for CLEAVE.

Replicates the exact 1x3 layout & palette of ICME Fig. 1 (docs/icme2027/figures/fig1_prism_pareto):
  (a) Full-Spectrum Quality Control: DINO-C vs DINO-S
  (b) Stronger Style Specificity: DINO-C vs CSD Top-1 (%)
  (c) Real-Time Performance at Scale: Cold-Start RGB->RGB Throughput (img/s, log) vs CSD Top-1 (%)

Overlays the two clean CLEAVE branches without One-Shot clutter:
  - CLEAVE P-Core Final (V35 calibrated 44M, 14.3 img/s @ 4090, s=0.60..1.50)
  - CLEAVE E-Core Original (1-NFE, 33.1 img/s @ 4090, l=0.25..1.00)
plus their unified non-dominated Ours Pareto Frontier against prominent external baselines
under identical Cross600 / S10B / Zero-DINO conditions.

Usage:
  python docs/performance/plot_cleave_pareto.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from exp.v32_nodino.plot_v32_pareto import (
    CANONICAL_TRAJECTORY,
    EXTERNAL_BASELINES,
    LEDGER_JSON,
    STANDALONE_ECORE_MAX,
)
from src.eval.pareto import frontier_indices
from src.utils.runtime import read_json

FIG_DIR = REPO / "docs/performance/figures"

# Fallback canonical V32 trajectory if runs/v32_nodino/v32_final_ledger.json is remote
V32_FALLBACK_CANONICAL = [
    {"knob": "0.40", "show_lbl": True,  "ips": 33.1, "seg": "ecore", "dc": 0.8560, "ds": 0.4077, "t1": 20.17},
    {"knob": "0.60", "show_lbl": True,  "ips": 33.1, "seg": "ecore", "dc": 0.7781, "ds": 0.4407, "t1": 38.83},
    {"knob": "0.75", "show_lbl": True,  "ips": 33.1, "seg": "ecore", "dc": 0.7204, "ds": 0.4671, "t1": 45.17},
    {"knob": "0.80", "show_lbl": False, "ips": 18.2, "seg": "pcore", "dc": 0.6585, "ds": 0.5087, "t1": 52.33},
    {"knob": "0.85", "show_lbl": True,  "ips": 18.2, "seg": "pcore", "dc": 0.6010, "ds": 0.5266, "t1": 62.33},
    {"knob": "0.93", "show_lbl": False, "ips": 18.2, "seg": "pcore", "dc": 0.5524, "ds": 0.5446, "t1": 65.67},
    {"knob": "1.00", "show_lbl": True,  "ips": 18.2, "seg": "pcore", "dc": 0.4896, "ds": 0.5628, "t1": 75.17},
    {"knob": "1.25", "show_lbl": True,  "ips": 18.5, "seg": "pcore", "dc": 0.4171, "ds": 0.5814, "t1": 77.33},
    {"knob": "1.35", "show_lbl": False, "ips": 18.5, "seg": "pcore", "dc": 0.3772, "ds": 0.5919, "t1": 77.33},
    {"knob": "1.50", "show_lbl": True,  "ips": 18.5, "seg": "pcore", "dc": 0.2805, "ds": 0.6054, "t1": 80.17},
]
V32_FALLBACK_EC_MAX = {"lbl": "E-Core (1.00)", "ips": 33.1, "dc": 0.5674, "ds": 0.5077, "t1": 67.17}

V35_FALLBACK_REPORTS = [
    {"arm": "O0_t50",     "group": "O0", "tau0": 0.50, "steps": 6, "dc": 0.6586, "ds": 0.4964, "t1": 14.50, "causal": 5.33,  "art": 66.67, "mv": 80.83, "inst": 69.17, "sg_aff": 0.3946, "ips": 1.35, "b8_ips": None},
    {"arm": "O1_t50",     "group": "O1", "tau0": 0.50, "steps": 6, "dc": 0.6598, "ds": 0.4954, "t1": 14.83, "causal": 6.17,  "art": 67.50, "mv": 75.00, "inst": 72.50, "sg_aff": 0.3949, "ips": 1.48, "b8_ips": None},
    {"arm": "O1_dpm_t25", "group": "O1", "tau0": 0.25, "steps": 6, "dc": 0.5332, "ds": 0.5388, "t1": 24.50, "causal": 16.33, "art": 68.33, "mv": 85.83, "inst": 75.83, "sg_aff": 0.4496, "ips": 3.52, "b8_ips": 3.31},
    {"arm": "O1_t20_w35", "group": "O1", "tau0": 0.20, "steps": 6, "dc": 0.4785, "ds": 0.5510, "t1": 29.50, "causal": 21.17, "art": 77.50, "mv": 86.67, "inst": 72.50, "sg_aff": 0.4667, "ips": 2.58, "b8_ips": 3.10},
    {"arm": "O1_t00_w35", "group": "O1", "tau0": 0.00, "steps": 6, "dc": 0.3705, "ds": 0.5658, "t1": 52.50, "causal": 40.67, "art": 82.50, "mv": 93.33, "inst": 81.67, "sg_aff": 0.4912, "ips": 1.76, "b8_ips": 2.42},
    {"arm": "O2_t30",     "group": "O2", "tau0": 0.30, "steps": 6, "dc": 0.4941, "ds": 0.5491, "t1": 34.50, "causal": 25.00, "art": 74.17, "mv": 84.17, "inst": 75.00, "sg_aff": 0.4572, "ips": 3.40, "b8_ips": 2.56},
    {"arm": "O3_t00",     "group": "O3", "tau0": 0.00, "steps": 6, "dc": 0.3221, "ds": 0.5470, "t1": 48.50, "causal": 36.00, "art": 89.17, "mv": 91.67, "inst": 79.17, "sg_aff": 0.4943, "ips": 3.30, "b8_ips": 2.39},
    {"arm": "O3_t30",     "group": "O3", "tau0": 0.30, "steps": 6, "dc": 0.4177, "ds": 0.5583, "t1": 42.67, "causal": 30.83, "art": 85.83, "mv": 92.50, "inst": 83.33, "sg_aff": 0.4907, "ips": 3.17, "b8_ips": 2.42},
    {"arm": "O3_t35",     "group": "O3", "tau0": 0.35, "steps": 6, "dc": 0.4361, "ds": 0.5540, "t1": 40.50, "causal": 29.00, "art": 78.33, "mv": 93.33, "inst": 85.00, "sg_aff": 0.4833, "ips": 3.46, "b8_ips": 4.41},
]


V36_FALLBACK_I2 = [
    {"arm": "v36_main_p2_I2_t00", "start_mode": "I2", "tau0": 0.00, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.5166, "ds": 0.5016, "t1": 56.17, "margin": 0.0274, "top5": 0.4473, "csls": 0.5300, "clip": 0.7167, "aff": 0.6092, "lpips": 0.6569, "same": 82.7, "same_dc": 0.6120, "wrong": 4.17, "causal": 52.00},
    {"arm": "v36_main_p2_I2_t35", "start_mode": "I2", "tau0": 0.35, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.5624, "ds": 0.5047, "t1": 54.83, "margin": 0.0267, "top5": 0.4516, "csls": 0.5400, "clip": 0.7196, "aff": 0.6122, "lpips": 0.6323, "same": 86.7, "same_dc": 0.6552, "wrong": 4.17, "causal": 50.67},
    {"arm": "v36_main_p2_I2_t50", "start_mode": "I2", "tau0": 0.50, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.6399, "ds": 0.4836, "t1": 43.83, "margin": -0.0306, "top5": 0.4309, "csls": 0.4450, "clip": 0.7087, "aff": 0.5962, "lpips": 0.5756, "same": 90.0, "same_dc": 0.7004, "wrong": 4.33, "causal": 39.50},
    {"arm": "v36_main_p2_I2_t65", "start_mode": "I2", "tau0": 0.65, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.7535, "ds": 0.4541, "t1": 26.33, "margin": -0.1082, "top5": 0.4018, "csls": 0.2683, "clip": 0.6896, "aff": 0.5719, "lpips": 0.5072, "same": 93.3, "same_dc": 0.7970, "wrong": 3.83, "causal": 22.50},
    {"arm": "v36_main_p2_I2_t80", "start_mode": "I2", "tau0": 0.80, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.8492, "ds": 0.4156, "t1": 14.17, "margin": -0.1914, "top5": 0.3672, "csls": 0.1267, "clip": 0.6698, "aff": 0.5427, "lpips": 0.4470, "same": 96.0, "same_dc": 0.8809, "wrong": 2.50, "causal": 11.67},
]

V36_FALLBACK_ABLATE = [
    {"arm": "v36_main_ablate_I0_t50", "start_mode": "I0", "tau0": 0.50, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.7087, "ds": 0.4645, "t1": 14.33, "margin": -0.1956, "top5": 0.4117, "csls": 0.1783, "clip": 0.6901, "aff": 0.5773, "lpips": 0.3342, "same": 91.3, "same_dc": 0.7427, "wrong": 5.17, "causal": 9.17},
    {"arm": "v36_main_ablate_I0_t65", "start_mode": "I0", "tau0": 0.65, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.8289, "ds": 0.4327, "t1": 4.50,  "margin": -0.2802, "top5": 0.3827, "csls": 0.0767, "clip": 0.6657, "aff": 0.5492, "lpips": 0.2340, "same": 93.3, "same_dc": 0.8437, "wrong": 2.17, "causal": 2.33},
    {"arm": "v36_main_ablate_I1_t50", "start_mode": "I1", "tau0": 0.50, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.6707, "ds": 0.4662, "t1": 24.33, "margin": -0.1277, "top5": 0.4135, "csls": 0.2433, "clip": 0.6959, "aff": 0.5811, "lpips": 0.4832, "same": 84.0, "same_dc": 0.7211, "wrong": 7.33, "causal": 17.00},
    {"arm": "v36_main_ablate_I1_t65", "start_mode": "I1", "tau0": 0.65, "wj": 3.8, "wc": 1.6, "steps": 6, "dc": 0.7850, "ds": 0.4391, "t1": 13.00, "margin": -0.1911, "top5": 0.3879, "csls": 0.1583, "clip": 0.6768, "aff": 0.5580, "lpips": 0.4060, "same": 90.0, "same_dc": 0.8192, "wrong": 4.67, "causal": 8.33},
]


def _v36_rows_from_file(path: Path, ips: float) -> list[dict[str, Any]]:
    raw = _load_json(path)
    if not isinstance(raw, list):
        return []
    out = []
    for d in raw:
        c = d["cross600"]
        s = d.get("same150") or {}
        t0 = float(d["tau0"])
        out.append({
            "arm": d["arm"],
            "knob": f"t{int(round(t0 * 100)):02d}",
            "start_mode": d["start_mode"],
            "tau0": t0,
            "wj": float(d["wj"]),
            "wc": float(d["wc"]),
            "steps": int(d["steps"]),
            "ips": ips,
            "dc": round(float(c["dino_c"]), 4),
            "ds": round(float(c["dino_s"]), 4),
            "t1": round(float(c["csd_top1"]) * 100.0, 2),
            "margin": round(float(c.get("csd_margin", 0.0)), 4),
            "top5": round(float(c.get("dino_s_top5", 0.0)), 4),
            "csls": round(float(c.get("csls_k10", 0.0)), 4),
            "clip": round(float(c.get("clip_s", 0.0)), 4),
            "aff": round(float(c.get("style_affinity", 0.0)), 4),
            "lpips": round(float(c.get("lpips", 0.0)), 4),
            "same": round(float(s.get("csd_top1", 0.0)) * 100.0, 1),
            "same_dc": round(float(s.get("dino_c", 0.0)), 4),
            "wrong": round(float(d.get("wrong_ctrl_top1", 0.0)) * 100.0, 2),
            "causal": round(float(d.get("causal_delta_pp", 0.0)), 2),
        })
    return sorted(out, key=lambda p: p["dc"])


def _collect_v36_ecore() -> dict[str, Any]:
    root = REPO / "runs/v36_art_foundation/measured"
    report = _load_json(root / "v36_ecore_full_report.json") or {}
    speed = report.get("speed_4090", {})
    groups = {"ref_ecore": [], "dual": [], "ecore_ablation": []}
    for group in ("standalone", "dual"):
        for row in report.get(group, []):
            metrics = row["cross600"]
            standalone = group == "standalone"
            main_dual = row["lam"] == 1.0 and not row["use_a3_post"]
            key = "ref_ecore" if standalone else "dual" if main_dual else "ecore_ablation"
            bench = speed.get("ecore_1nfe" if standalone else "dual_ecore_pcore", {})
            groups[key].append({
                "arm": row["arm"], "knob": row["arm"].removeprefix("v36_ecore_"),
                "lam": row["lam"], "tau0": row["tau0"],
                "dc": float(metrics["dino_c"]), "ds": float(metrics["dino_s"]),
                "t1": float(metrics["csd_top1"]) * 100.0,
                "lpips": float(metrics["lpips"]),
                "same": float(row["same150"]["csd_top1"]) * 100.0,
                "causal": row.get("causal_delta_pp"),
                "ips": bench.get("b1_ips"),
                "speed_measured": row["lam"] == 1.0 and (standalone or (main_dual and row["tau0"] == 0.65)),
            })
    return {
        **{key: sorted(rows, key=lambda point: point["dc"]) for key, rows in groups.items()},
        "training": _load_json(root / "v36_ecore_training_diag.json") or [],
    }


def _collect_v36_reports() -> dict[str, Any]:
    """Load V36 CLEAVE-One (Zero-DINO whole-WikiArt foundation) measured reports or verified fallback."""
    v36_dir = REPO / "runs/v36_art_foundation/measured"
    spd = _load_json(v36_dir / "v36_speed_4090.json") or {
        "b1_ips": 7.84, "b1_ms": 127.51, "b8_ips": 14.05, "b8_ms_per_img": 71.17, "b16_ips": 13.5, "b16_ms_per_img": 74.09,
    }
    ips = float(spd.get("b1_ips", 7.84))
    i2 = _v36_rows_from_file(v36_dir / "v36_main_p2_I2_tau_sweep.json", ips)
    if not i2:
        i2 = [{**r, "knob": f"t{int(round(r['tau0'] * 100)):02d}", "ips": ips} for r in V36_FALLBACK_I2]
    i0 = _v36_rows_from_file(v36_dir / "v36_main_ablate_I0_tau_sweep.json", ips)
    if not i0:
        i0 = [{**r, "knob": f"t{int(round(r['tau0'] * 100)):02d}", "ips": ips} for r in V36_FALLBACK_ABLATE if r["start_mode"] == "I0"]
    i1 = _v36_rows_from_file(v36_dir / "v36_main_ablate_I1_tau_sweep.json", ips)
    if not i1:
        i1 = [{**r, "knob": f"t{int(round(r['tau0'] * 100)):02d}", "ips": ips} for r in V36_FALLBACK_ABLATE if r["start_mode"] == "I1"]
    return {"speed": spd, "i2": i2, "i0": i0, "i1": i1, **_collect_v36_ecore()}


def _collect_v35_reports() -> list[dict[str, Any]]:
    """Load completed V35 CLEAVE-One full reports from disk if present, else embedded snapshot."""
    v35_dir = REPO / "runs/v35_cleave_one/measured"
    loaded = []
    if v35_dir.exists():
        for fn in sorted(v35_dir.glob("*_full_report.json")):
            d = read_json(fn)
            c = d["test750_cross600"]
            sg = d.get("sg25") or {}
            arm = d["arm"]
            loaded.append({
                "arm": arm,
                "group": arm.split("_")[0],
                "tau0": float(d["tau0"]),
                "steps": int(d["steps"]),
                "dc": round(float(c["dino_c"]), 4),
                "ds": round(float(c["dino_s"]), 4),
                "t1": round(float(c["csd_top1"]) * 100.0, 2),
                "causal": round(float(d["test750_wrong_ctrl"]["causal_delta_pp"]), 2),
                "art": round(float(d["artist_ood"]["follow_2way"]) * 100.0, 2),
                "mv": round(float(d["movement_ood"]["follow_2way"]) * 100.0, 2),
                "inst": round(float(d["instance_swap"]["follow_2way"]) * 100.0, 2),
                "sg_aff": round(float(sg.get("style_affinity", 0.0)), 4),
                "ips": float(sg.get("e2e_img_per_sec", 0.0)),
                "b8_ips": sg.get("e2e_batch8_img_per_sec"),
            })
    return loaded if len(loaded) >= len(V35_FALLBACK_REPORTS) else V35_FALLBACK_REPORTS


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_curve(levels: dict[str, dict[str, Any]], *, ips: float | None = None, branch: str = "") -> list[dict[str, Any]]:
    pts = []
    for k, m in levels.items():
        if "wrong" in k:
            continue
        pts.append({
            "knob": k,
            "branch": branch,
            "dc": round(float(m["dino_c"]), 4),
            "ds": round(float(m["dino_s"]), 4),
            "t1": round(float(m["csd_top1"]) * 100.0, 2),
            "clip": round(float(m.get("clip_s", 0.0)), 4),
            "lpips": round(float(m.get("lpips", 0.0)), 4),
            "same": round(float(m.get("same150_top1", 0.0)) * 100.0, 1),
            "ips": ips,
        })
    return sorted(pts, key=lambda p: p["dc"])


def collect_triptych_data() -> dict[str, Any]:
    """Assemble verified external baselines, canonical V32 P/E-Core, V33, and V34 datasets."""
    if LEDGER_JSON.exists():
        ledger = read_json(LEDGER_JSON)["spectrum"]
        v32_traj = []
        for key, knob, show_lbl, ips, seg in CANONICAL_TRAJECTORY:
            m = ledger[key]
            v32_traj.append({
                "knob": knob,
                "show_lbl": show_lbl,
                "ips": ips,
                "seg": seg,
                "dc": round(float(m["dino_c"]), 4),
                "ds": round(float(m["dino_s"]), 4),
                "t1": round(float(m["csd_top1"]) * 100.0, 2),
            })
        ek, elbl, eips = STANDALONE_ECORE_MAX
        em = ledger[ek]
        v32_ec_max = {
            "lbl": elbl,
            "ips": eips,
            "dc": round(float(em["dino_c"]), 4),
            "ds": round(float(em["dino_s"]), 4),
            "t1": round(float(em["csd_top1"]) * 100.0, 2),
        }
    else:
        v32_traj = V32_FALLBACK_CANONICAL
        v32_ec_max = V32_FALLBACK_EC_MAX

    ext_list = []
    for name, dc, ds, t1, sec, tier in EXTERNAL_BASELINES:
        short = name.split(" (")[0]
        ext_list.append({
            "name": name,
            "short": short,
            "dc": dc,
            "ds": ds,
            "t1": t1,
            "sec": sec,
            "ips": round(1.0 / sec, 4),
            "tier": tier,
        })

    fa_idx = frontier_indices([(b["dc"], b["ds"]) for b in ext_list])
    fb_idx = frontier_indices([(b["dc"], b["t1"]) for b in ext_list])
    fc_idx = frontier_indices([(b["ips"], b["t1"]) for b in ext_list])

    sd = _load_json(REPO / "docs/archive/historical/v34/data/stage_d_report.json")
    c2a3 = _load_json(REPO / "docs/archive/historical/v34/data/c2_a3_control_report.json")
    sc = _load_json(REPO / "docs/archive/historical/v34/data/stage_c_report.json")
    sa = _load_json(REPO / "docs/archive/historical/v34/data/stage_a_report.json")
    sb = _load_json(REPO / "docs/archive/historical/v34/data/stage_b_report.json")
    p2 = _load_json(REPO / "docs/archive/historical/v33/data/p2_report.json")

    v34_ips = float(sd["cold_start_rgb_to_rgb_speed"]["b16_ips"]) if sd else 14.5
    v34_winner = _extract_curve(c2a3["levels"], ips=v34_ips) if c2a3 else []
    v34_c2 = _extract_curve(sc["arms"]["C2_44m_q32"]["levels"], ips=v34_ips) if sc else []
    v34_d_merged = _extract_curve(sd["test750_levels"], ips=v34_ips) if sd else []
    v33_s2 = _extract_curve(p2["arms"]["P2_S2_hi32_pert30"]["levels"], ips=15.0) if p2 else []

    holdout_pts = []
    if sd and "holdout_750" in sd:
        for k, v in sd["holdout_750"].items():
            c = v["cross600"]
            holdout_pts.append({
                "label": k, "dc": round(c["dino_c"], 4), "ds": round(c["dino_s"], 4),
                "t1": round(c["csd_top1"] * 100.0, 2), "lpips": round(c["lpips"], 4),
                "same": round(v["same150"]["csd_top1"] * 100.0, 1),
            })
    if c2a3 and "holdout" in c2a3:
        for k, v in c2a3["holdout"].items():
            c = v["cross600"]
            holdout_pts.append({
                "label": k, "dc": round(c["dino_c"], 4), "ds": round(c["dino_s"], 4),
                "t1": round(c["csd_top1"] * 100.0, 2), "lpips": round(c["lpips"], 4),
                "same": round(v["same150"]["csd_top1"] * 100.0, 1),
            })

    stage_a_pts = []
    if sa:
        for mode in ("A0", "A1", "A2", "A3"):
            for kl in ("s085", "s100"):
                m = sa["arms"].get(f"StageA_{mode}_{kl}")
                if m:
                    stage_a_pts.append({
                        "label": f"{mode}_{kl}", "mode": mode, "knot": kl,
                        "dc": round(float(m["dino_c"]), 4), "ds": round(float(m["dino_s"]), 4),
                        "t1": round(float(m["csd_top1"]) * 100.0, 2),
                        "min_s": round(float(m["per_tgt_dino_s"]["Min"]), 4),
                    })

    stage_b_curves = {}
    if sb:
        for k in ("B0_k8_discrete", "B1_inst_417", "B2_inst_tex1101"):
            if k in sb["arms"]:
                stage_b_curves[k] = _extract_curve(sb["arms"][k]["levels"], ips=18.2)

    p8 = _load_json(REPO / "docs/archive/historical/v35/data/p8_final_report.json")
    p9 = _load_json(REPO / "docs/archive/historical/v35/data/p9_paper_audit_report.json")
    p7 = _load_json(REPO / "docs/archive/historical/v35/data/p7_biglittle_report.json")
    p3 = _load_json(REPO / "docs/archive/historical/v35/data/p3_stiefel_poolc_report.json")
    p4 = _load_json(REPO / "docs/archive/historical/v35/data/p4_seed2_report.json")
    p5 = _load_json(REPO / "docs/archive/historical/v35/data/p5_duration_report.json")

    v35_final_ips = float(p8["perf_4090"]["speed"]["b16_ips"]) if p8 else 14.3
    if p9 and "p9a_high_content_and_handoff" in p9:
        v35_final = _extract_curve(p9["p9a_high_content_and_handoff"]["pcore_full_levels"], ips=v35_final_ips, branch="pcore")
        v35_eonly = _extract_curve(p9["p9a_high_content_and_handoff"]["ecore_a0_sweep"], ips=33.1, branch="ecore")
        v35_ea3 = _extract_curve(p9["p9a_high_content_and_handoff"]["ecore_a3_sweep"], ips=32.5, branch="ecore_a3")
    else:
        v35_final = _extract_curve(p8["test750_levels"], ips=v35_final_ips, branch="pcore") if p8 else []
        v35_eonly = _extract_curve(p7["e_only"], ips=33.1, branch="ecore") if p7 else []
        v35_ea3 = []
    v35_ponly = _extract_curve(p7["p_only_src_chroma"], ips=None) if p7 else []
    p9_ponly_a3 = _extract_curve(p9["p9c_unified_ep_necessity"]["P9_Ponly_full_a3"]["levels"], ips=None) if (p9 and "p9c_unified_ep_necessity" in p9) else []
    p9_u58_self = _extract_curve(p9["p9e_iso_param_shared_backbone"]["self_ep_levels"], ips=13.1) if (p9 and "p9e_iso_param_shared_backbone" in p9) else []

    sparse16_path = REPO / "runs/sparse16_cleave_16h/REPORT.json"
    sparse16_report = _load_json(sparse16_path)
    sparse16_pts, sparse16_all = [], []
    sparse16_highlights = ("P4_EA75_R1", "EXT_E75_dense_D18_K1", "P1_E75_dense_D12_K1", "P1_E75_dense_D18_K4")
    if sparse16_report and sparse16_report.get("protocol", {}).get("n_total") == 750:
        for arm in sparse16_report.get("arms", []):
            pt = {
                "knob": arm["arm"], "branch": "sparse16_exploration",
                "dc": round(float(arm["dino_c"]), 4), "ds": round(float(arm["dino_s"]), 4),
                "t1": round(float(arm["csd_top1"]) * 100.0, 2),
                "lpips": round(float(arm["lpips"]), 4),
                "ips": None, "same": round(float(arm["same_top1"]) * 100.0, 1),
            }
            sparse16_all.append(pt)
            if arm["arm"] in sparse16_highlights:
                sparse16_pts.append(pt)

    # Clean combined Ours Pareto across V35 P-Core (s=0.60..1.50) + Original E-Core (l=0.25..1.00)
    ours_pcore = [p for p in v35_final if p["knob"] != "tau0"]
    ours_ecore = [p for p in v35_eonly if p["knob"] != "l000"]
    distillation = (_load_json(REPO / 'docs/performance/data/3060_distillation_summary.json') or {}).get('points', [])
    qualified = [p for p in distillation if p.get('non_inferiority_pass')]
    ours_union = ours_pcore + ours_ecore + qualified + sparse16_pts
    ours_fa_idx = frontier_indices([(p["dc"], p["ds"]) for p in ours_union]) if ours_union else []
    ours_fb_idx = frontier_indices([(p["dc"], p["t1"]) for p in ours_union]) if ours_union else []
    speed_union = [p for p in ours_union if p.get('ips') and p not in qualified]
    ours_fc_idx = frontier_indices([(p["ips"], p["t1"]) for p in speed_union]) if speed_union else []

    if p9 and "p9d_artist_and_work_holdout" in p9:
        ho_lv = p9["p9d_artist_and_work_holdout"]["holdout_levels"]
        for hk, hlabel in [("final_s085", "V35_Final_s085"), ("final_s100", "V35_Final_s100"), ("seed2_s085", "V35_Seed2_s085"), ("seed2_s100", "V35_Seed2_s100")]:
            if hk in ho_lv:
                c = ho_lv[hk]["cross600"]
                holdout_pts.append({
                    "label": hlabel, "dc": round(c["dino_c"], 4), "ds": round(c["dino_s"], 4),
                    "t1": round(c["csd_top1"] * 100.0, 2), "lpips": round(c["lpips"], 4),
                    "same": round(ho_lv[hk]["same150"]["csd_top1"] * 100.0, 1),
                })
    elif p8 and "holdout_s085" in p8:
        for hk, hlabel in [("final", "V35_Final_s085"), ("seed2_r0", "V35_Seed2_s085")]:
            if hk in p8["holdout_s085"]:
                c = p8["holdout_s085"][hk]["cross600"]
                holdout_pts.append({
                    "label": hlabel, "dc": round(c["dino_c"], 4), "ds": round(c["dino_s"], 4),
                    "t1": round(c["csd_top1"] * 100.0, 2), "lpips": round(c["lpips"], 4),
                    "same": round(p8["holdout_s085"][hk]["same150"]["csd_top1"] * 100.0, 1),
                })

    p3_curves = {}
    if p3 and "arms" in p3:
        for k, a in p3["arms"].items():
            p3_curves[k] = _extract_curve(a["levels"], ips=v35_final_ips)
    p4_curves = {}
    if p4 and "arms" in p4:
        for k, a in p4["arms"].items():
            p4_curves[k] = _extract_curve(a["levels"], ips=v35_final_ips)
    p5_points = []
    if p5 and "curve" in p5:
        for k, a in p5["curve"].items():
            m = a["s100"]
            p5_points.append({
                "label": k, "step": int(a["step"]), "weight": a["weight"],
                "dc": round(float(m["dino_c"]), 4), "ds": round(float(m["dino_s"]), 4),
                "t1": round(float(m["csd_top1"]) * 100.0, 2),
                "same": round(float(m["same150_top1"]) * 100.0, 1),
            })

    v35_all = _collect_v35_reports()
    v35_o3 = sorted([r for r in v35_all if r["group"] == "O3"], key=lambda p: p["dc"])
    v35_o1 = sorted([r for r in v35_all if r["group"] == "O1"], key=lambda p: p["dc"])
    v36 = _collect_v36_reports()
    r3_data = _load_json(REPO / "docs/performance/data/r3_evidence_points.json") or {}
    r3_points = [p for p in r3_data.get("points", [])
                 if p.get("n_total") == 750 and p.get("n_cross") == 600]

    s3060_raw = _load_json(REPO / "docs/performance/data/3060_profile_summary.json")
    rtx3060: dict[str, Any] = {}
    if s3060_raw:
        p0_e_sweep = s3060_raw["p0_reference"]["e_only_host_sweep"]
        p0_p_sweep = s3060_raw["p0_reference"]["e_to_p_host_sweep"]
        p2_e_sweep = s3060_raw["p2_optimized"]["e_only_host_sweep"]
        p2_p_sweep = s3060_raw["p2_optimized"]["e_to_p_host_sweep"]

        def _by_bs(sweep: list[dict[str, Any]], bs: int) -> dict[str, Any]:
            for row in sweep:
                if int(row["batch_size"]) == bs:
                    return row
            return sweep[0]

        ref_e_b4 = round(1000.0 / float(_by_bs(p0_e_sweep, 4)["gpu_per_img_p50_ms"]), 2)
        ref_p_b4 = round(1000.0 / float(_by_bs(p0_p_sweep, 4)["gpu_per_img_p50_ms"]), 2)
        opt_e_b2 = round(1000.0 / float(_by_bs(p2_e_sweep, 2)["gpu_per_img_p50_ms"]), 2)
        opt_p_b4 = round(1000.0 / float(_by_bs(p2_p_sweep, 4)["gpu_per_img_p50_ms"]), 2)
        fast5_b4_ms = float(s3060_raw["ablation_summary"]["p3_fast_euler5"]["p_b4_ms"])
        fast5_b4_ips = round(1000.0 / fast5_b4_ms, 2)

        sums = s3060_raw["test750_quality_gate"]["summaries"]

        def _3060_pts(prefix: str, keys: list[tuple[str, str]], ips: float, hw: str) -> list[dict[str, Any]]:
            out = []
            for arm_key, knob in keys:
                if arm_key not in sums:
                    continue
                item = sums[arm_key]
                c = item["cross600"]
                s = item["same150"]
                out.append({
                    "knob": knob,
                    "arm": arm_key,
                    "hw": hw,
                    "dc": round(float(c["dino_c"]), 4),
                    "ds": round(float(c["dino_s"]), 4),
                    "t1": round(float(c["csd_top1"]) * 100.0, 2),
                    "lpips": round(float(c["lpips"]), 4),
                    "same": round(float(s["csd_top1"]) * 100.0, 1),
                    "ips": ips,
                })
            return out

        e_knobs = [("e_l050", "l050"), ("e_l060", "l060")]
        p_knobs = [("p_s060", "s060"), ("p_s085", "s085"), ("p_s100", "s100"), ("p_s150", "s150")]
        rtx3060 = {
            "ref_e": _3060_pts("reference_", [("reference_" + k, lbl) for k, lbl in e_knobs], ref_e_b4, "3060 Ref B4"),
            "opt_e": _3060_pts("optimized_", [("optimized_" + k, lbl) for k, lbl in e_knobs], opt_e_b2, "3060 Opt B2"),
            "ref_p": _3060_pts("reference_", [("reference_" + k, lbl) for k, lbl in p_knobs], ref_p_b4, "3060 Ref B4"),
            "opt_p": _3060_pts("optimized_", [("optimized_" + k, lbl) for k, lbl in p_knobs], opt_p_b4, "3060 Opt B4"),
            "fast5_p": _3060_pts("fast_", [("fast_" + k, lbl) for k, lbl in p_knobs], fast5_b4_ips, "3060 Fast-5 B4"),
            "speeds": {
                "ref_e_b1": round(float(_by_bs(p0_e_sweep, 1)["throughput_img_s"]), 2),
                "ref_e_b4": ref_e_b4,
                "opt_e_b1": round(float(_by_bs(p2_e_sweep, 1)["throughput_img_s"]), 2),
                "opt_e_b2": opt_e_b2,
                "opt_e_b4": round(float(_by_bs(p2_e_sweep, 4)["throughput_img_s"]), 2),
                "ref_p_b1": round(float(_by_bs(p0_p_sweep, 1)["throughput_img_s"]), 2),
                "ref_p_b4": ref_p_b4,
                "opt_p_b1": round(float(_by_bs(p2_p_sweep, 1)["throughput_img_s"]), 2),
                "opt_p_b4": opt_p_b4,
                "fast5_p_b1": round(1000.0 / float(s3060_raw["ablation_summary"]["p3_fast_euler5"]["p_b1_ms"]), 2),
                "fast5_p_b4": fast5_b4_ips,
            },
        }

    return {
        "external": ext_list,
        "ext_front_a": [ext_list[i] for i in fa_idx],
        "ext_front_b": [ext_list[i] for i in fb_idx],
        "ext_front_c": [ext_list[i] for i in fc_idx],
        "ours_pcore": ours_pcore,
        "ours_ecore": ours_ecore,
        "sparse16_exploration": sparse16_pts,
        "sparse16_all": sparse16_all,
        "ours_front_a": [ours_union[i] for i in ours_fa_idx],
        "ours_front_b": [ours_union[i] for i in ours_fb_idx],
        "ours_front_c": [speed_union[i] for i in ours_fc_idx],
        "distillation": distillation,
        "v32_ecore": [p for p in v32_traj if p["seg"] == "ecore"],
        "v32_pcore": [p for p in v32_traj if p["seg"] == "pcore"],
        "v32_ec_max": v32_ec_max,
        "v34_winner": v34_winner,
        "v34_c2": v34_c2,
        "v34_d_merged": v34_d_merged,
        "v33_s2": v33_s2,
        "v34_ips": v34_ips,
        "v35_final": v35_final,
        "v35_final_ips": v35_final_ips,
        "v35_eonly": v35_eonly,
        "v35_ea3": v35_ea3,
        "v35_ponly": v35_ponly,
        "p9_ponly_a3": p9_ponly_a3,
        "p9_u58_self": p9_u58_self,
        "p3_curves": p3_curves,
        "p4_curves": p4_curves,
        "p5_points": p5_points,
        "v35_all": v35_all,
        "v35_o3": v35_o3,
        "v35_o1": v35_o1,
        "v36_i2": v36["i2"],
        "v36_i0": v36["i0"],
        "v36_i1": v36["i1"],
        "v36_speed": v36["speed"],
        "v36_ref_ecore": v36["ref_ecore"],
        "v36_dual": v36["dual"],
        "v36_ecore_ablation": v36["ecore_ablation"],
        "v36_ecore_training": v36["training"],
        "stage_a": stage_a_pts,
        "stage_b": stage_b_curves,
        "holdout": holdout_pts,
        "rtx3060": rtx3060,
        "r3_points": r3_points,
    }


def save_matplotlib_triptych(data: dict[str, Any]) -> None:
    """Save clean 1x3 paper-style Pareto Triptych SVG/PNG matching original palette & aesthetic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    TEAL, TEAL_DARK = "#0d9488", "#115e59"
    FINAL_GRN, FINAL_DARK = "#059669", "#064e3b"
    AMBER, AMBER_DARK = "#d97706", "#78350f"
    HEAVY_PURPLE = "#7c3aed"
    LIGHT_BLUE = "#0284c7"
    SLATE_FRONT = "#64748b"
    INK = "#0f172a"

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.2,
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.3,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13.9, 4.55), dpi=240)
    pc = data["ours_pcore"]
    ec = data["ours_ecore"]
    v36 = data.get("v36_i2", [])
    ext = data["external"]
    stroke = [pe.withStroke(linewidth=2.4, foreground="white")]

    def _ann(ax, txt: str, xy, off, *, ha="left", col=INK, bold=False, fs=7.3, leader=False):
        arrow = dict(arrowstyle="-", color="#94a3b8", lw=0.7, shrinkA=0, shrinkB=3.5) if leader else None
        ax.annotate(
            txt, xy=xy, xytext=off, textcoords="offset points", ha=ha, va="center",
            fontsize=fs, color=col, fontweight="bold" if bold else "normal",
            arrowprops=arrow, path_effects=stroke, zorder=12,
        )

    def _draw_ext(ax, x_key: str, y_key: str, front_pts: list[dict], offs: dict[str, tuple[tuple[int, int], str, bool]]):
        ax.plot([p[x_key] for p in front_pts], [p[y_key] for p in front_pts],
                "--", color=SLATE_FRONT, lw=1.6, alpha=0.88, zorder=3)
        for b in ext:
            if b["short"] == "StyleGallery":
                ax.scatter([b[x_key]], [b[y_key]], marker="*", s=185, c=HEAVY_PURPLE, edgecolors="#3b0764", lw=0.9, zorder=8)
            elif b["tier"] == "heavy":
                ax.scatter([b[x_key]], [b[y_key]], marker="^", s=62, c="#8b5cf6", alpha=0.92, edgecolors="#3b0764", lw=0.75, zorder=6)
            else:
                ax.scatter([b[x_key]], [b[y_key]], marker="s", s=52, c=LIGHT_BLUE, alpha=0.92, edgecolors="#075985", lw=0.75, zorder=6)
            if b["short"] in offs:
                off, ha, ldr = offs[b["short"]]
                col = "#4c1d95" if (b["short"] == "StyleGallery" or b["tier"] == "heavy") else "#075985"
                _ann(ax, b["name"] if b["short"] == "StyleGallery" else b["short"], (b[x_key], b[y_key]), off,
                     ha=ha, col=col, bold=True, fs=7.2, leader=ldr)

    def _draw_ours(ax, x_key: str, y_key: str, ours_front: list[dict], *, speed_panel: bool = False):
        if not speed_panel:
            for point in data.get('distillation', []):
                ax.scatter([point[x_key]], [point[y_key]], marker='x', s=32, color='#a855f7', alpha=.7, zorder=9)
        if ours_front:
            fx = [p[x_key] for p in ours_front]
            fy = [p[y_key] for p in ours_front]
            ax.plot(fx, fy, "-", color="#10b981", lw=5.4, alpha=0.22, solid_capstyle="round", zorder=5)
            ax.plot(fx, fy, "--", color=FINAL_DARK, lw=1.65, alpha=0.92, zorder=10)

        if not speed_panel:
            ax.plot([p[x_key] for p in ec], [p[y_key] for p in ec], "-", color=TEAL, lw=2.4, zorder=6)
            ax.plot([p[x_key] for p in pc], [p[y_key] for p in pc], "-", color=FINAL_GRN, lw=2.9, zorder=8)
        else:
            ax.plot([ec[0][x_key], ec[-1][x_key]], [min(p[y_key] for p in ec), max(p[y_key] for p in ec)],
                    "-", color=TEAL, lw=2.4, alpha=0.85, zorder=6)
            ax.plot([pc[0][x_key], pc[-1][x_key]], [min(p[y_key] for p in pc), max(p[y_key] for p in pc)],
                    "-", color=FINAL_GRN, lw=2.9, alpha=0.90, zorder=8)

        ax.scatter([p[x_key] for p in ec], [p[y_key] for p in ec],
                   marker="D", s=44, c=TEAL, edgecolors=TEAL_DARK, lw=0.95, zorder=7)
        ax.scatter([p[x_key] for p in pc], [p[y_key] for p in pc],
                   marker="o", s=54, c=FINAL_GRN, edgecolors=FINAL_DARK, lw=1.0, zorder=9)
        if not speed_panel and data.get("sparse16_exploration"):
            pts = data["sparse16_exploration"]
            ax.scatter([p[x_key] for p in pts], [p[y_key] for p in pts],
                       marker="*", s=155, c=AMBER, edgecolors=AMBER_DARK, linewidths=0.9, zorder=11)
        if v36:
            if not speed_panel:
                ax.plot([p[x_key] for p in v36], [p[y_key] for p in v36], "-.", color=AMBER, lw=2.1, zorder=8)
            else:
                ax.plot([v36[0][x_key], v36[-1][x_key]], [min(p[y_key] for p in v36), max(p[y_key] for p in v36)],
                        "-.", color=AMBER, lw=2.1, alpha=0.88, zorder=8)
            ax.scatter([p[x_key] for p in v36], [p[y_key] for p in v36],
                       marker="v", s=50, c=AMBER, edgecolors=AMBER_DARK, lw=0.9, zorder=10)
        for key, color, marker in (("v36_ref_ecore", "#2563eb", "s"), ("v36_dual", "#e11d48", "P"), ("v36_ecore_ablation", "#e11d48", "x")):
            points = [point for point in data.get(key, []) if not speed_panel or point["speed_measured"]]
            if not points:
                continue
            if not speed_panel and key != "v36_ecore_ablation":
                ax.plot([point[x_key] for point in points], [point[y_key] for point in points], ":", color=color, lw=1.5, zorder=8)
            ax.scatter([point[x_key] for point in points], [point[y_key] for point in points], marker=marker, s=34, color=color, zorder=10)
        r3_points = [point for point in data.get("r3_points", [])
                     if not speed_panel or (point.get("ips") is not None and float(point["ips"]) > 0)]
        if r3_points:
            for branch,marker,color,edge in (
                ('r3_factorial','X','#c026d3','#701a75'),
                ('r3_deployment','X','#c026d3','#701a75'),
                ('r3_matched_reference','D','#d97706','#92400e'),
                ('r3_baseline_rescore','o','#2563eb','#1e3a8a')):
                selected=[p for p in r3_points if p.get('branch')==branch]
                if not selected:
                    continue
                ax.scatter([point[x_key] for point in selected], [point[y_key] for point in selected],
                           marker=marker, s=45, c=color, edgecolors=edge, linewidths=0.8, zorder=13)
            if speed_panel:
                for point in r3_points:
                    _ann(ax, point["label"].replace("R3 ", ""), (point[x_key], point[y_key]),
                         (5, 6), ha="left", col="#86198f", bold=True, fs=6.5, leader=True)

    # Panel (a): DINO-C vs DINO-S
    ax_a.axvspan(0.65, 0.95, color="#ecfdf5", alpha=0.45, zorder=0)
    _draw_ext(ax_a, "dc", "ds", data["ext_front_a"], {
        "StyleGallery": ((6, 2), "left", True),
        "StyleShot": ((6, -6), "left", False),
        "StyleID": ((6, 1), "left", False),
        "Qwen-Img-2.1T": ((-6, -8), "right", True),
        "AesPA-Net": ((-6, 6), "right", False),
        "StyTr2": ((-6, -1), "right", False),
        "Seedream 4.5": ((-6, -8), "right", True),
        "SaMAM": ((-6, 3), "right", False),
        "CUT": ((6, 5), "left", False),
        "Hist2Style": ((-7, -5), "right", False),
    })
    _draw_ours(ax_a, "dc", "ds", data["ours_front_a"])
    for p in pc:
        if p["knob"] in ("s060", "s075", "s085", "s100", "s125", "s150"):
            lbl_s = "s=" + p["knob"][1] + "." + p["knob"][2:]
            off_m = {"s060": (-5, 8), "s075": (5, 7), "s085": (5, 8), "s100": (-5, -10), "s125": (5, 9), "s150": (4, 10)}
            ha_m = "right" if p["knob"] in ("s060", "s100") else "left"
            _ann(ax_a, lbl_s, (p["dc"], p["ds"]), off_m[p["knob"]], ha=ha_m, col=FINAL_DARK, bold=True, fs=7.3)
    for p in ec:
        if p["knob"] in ("l025", "l040", "l055", "l100"):
            lbl_e = "E " + p["knob"][1] + "." + p["knob"][2:]
            off_e = {"l025": (0, 10), "l040": (6, 8), "l055": (-7, -7), "l100": (-6, -9)}
            ha_e = "center" if p["knob"] == "l025" else ("left" if p["knob"] == "l040" else "right")
            _ann(ax_a, lbl_e, (p["dc"], p["ds"]), off_e[p["knob"]], ha=ha_e, col=TEAL_DARK, bold=True, fs=7.1)
    for p in v36:
        if p["knob"] in ("t00", "t35", "t50", "t65", "t80"):
            off_v = {"t00": (0, -11), "t35": (5, -9), "t50": (6, -7), "t65": (-6, -9), "t80": (-6, -8)}
            ha_v = "center" if p["knob"] == "t00" else ("right" if p["knob"] in ("t65", "t80") else "left")
            _ann(ax_a, f"V36 τ={p['tau0']:.2f}".rstrip("0").rstrip("."), (p["dc"], p["ds"]), off_v[p["knob"]], ha=ha_v, col=AMBER_DARK, bold=True, fs=6.7)
    spn = {p["knob"]: p for p in data.get("sparse16_exploration", [])}
    if "P4_EA75_R1" in spn:
        p = spn["P4_EA75_R1"]
        _ann(ax_a, "EA75+R1", (p["dc"], p["ds"]), (-9, 6), ha="right", col=AMBER_DARK, bold=True, fs=6.9, leader=True)
    ax_a.set_xlim(0.28, 0.95)
    ax_a.set_ylim(0.35, 0.618)
    ax_a.set_title("(a) Full-Spectrum Quality Control", fontweight="bold", pad=8)
    ax_a.set_xlabel("DINO-C (Content Preservation) ↑", fontweight="bold")
    ax_a.set_ylabel("DINO-S (Style Similarity) ↑", fontweight="bold")
    ax_a.grid(True, ls="--", lw=0.45, alpha=0.45)

    # Panel (b): DINO-C vs CSD Top-1 (%)
    ax_b.axvspan(0.65, 0.95, color="#ecfdf5", alpha=0.45, zorder=0)
    _draw_ext(ax_b, "dc", "t1", data["ext_front_b"], {
        "StyleGallery": ((-6, -5), "right", True),
        "StyleShot": ((6, 2), "left", False),
        "StyleID": ((6, 1), "left", False),
        "Qwen-Img-2.1T": ((-6, 7), "right", True),
        "AesPA-Net": ((-6, -3), "right", False),
        "StyTr2": ((-7, -4), "right", False),
        "Seedream 4.5": ((0, -11), "center", True),
        "SaMAM": ((-6, 5), "right", False),
        "CUT": ((6, 4), "left", False),
        "Hist2Style": ((-6, 6), "right", False),
    })
    _draw_ours(ax_b, "dc", "t1", data["ours_front_b"])
    for p in pc:
        if p["knob"] in ("s060", "s075", "s085", "s100", "s125", "s150"):
            lbl_s = "s=" + p["knob"][1] + "." + p["knob"][2:]
            off_b = {"s060": (-5, 8), "s075": (5, 7), "s085": (5, 8), "s100": (6, 7), "s125": (6, 6), "s150": (0, -12)}
            ha_b = "right" if p["knob"] == "s060" else ("center" if p["knob"] == "s150" else "left")
            _ann(ax_b, lbl_s, (p["dc"], p["t1"]), off_b[p["knob"]], ha=ha_b, col=FINAL_DARK, bold=True, fs=7.3)
    for p in ec:
        if p["knob"] in ("l025", "l040", "l055", "l100"):
            lbl_e = "E " + p["knob"][1] + "." + p["knob"][2:]
            off_eb = {"l025": (-7, 4), "l040": (6, 8), "l055": (6, -5), "l100": (-6, -6)}
            ha_eb = "right" if p["knob"] in ("l025", "l100") else "left"
            _ann(ax_b, lbl_e, (p["dc"], p["t1"]), off_eb[p["knob"]], ha=ha_eb, col=TEAL_DARK, bold=True, fs=7.1)
    for p in v36:
        if p["knob"] in ("t00", "t35", "t50", "t65", "t80"):
            off_vb = {"t00": (-5, 8), "t35": (5, 7), "t50": (6, -6), "t65": (6, -6), "t80": (-6, -8)}
            ha_vb = "right" if p["knob"] in ("t00", "t80") else "left"
            _ann(ax_b, f"τ={p['tau0']:.2f}".rstrip("0").rstrip("."), (p["dc"], p["t1"]), off_vb[p["knob"]], ha=ha_vb, col=AMBER_DARK, bold=True, fs=6.8)
    sp_short_b = {"P4_EA75_R1": "EA75+R1", "EXT_E75_dense_D18_K1": "E75+R1 D18 K1",
                  "P1_E75_dense_D12_K1": "E75+R1 D12 K1", "P1_E75_dense_D18_K4": "E75+R1 D18 K4"}
    sp_off_b = {"P4_EA75_R1": ((-9, 6), "right"), "EXT_E75_dense_D18_K1": ((0, 10), "center"),
                "P1_E75_dense_D12_K1": ((8, -1), "left"), "P1_E75_dense_D18_K4": ((8, 5), "left")}
    for p in data.get("sparse16_exploration", []):
        if p["knob"] in sp_short_b:
            off, ha = sp_off_b[p["knob"]]
            _ann(ax_b, f"{sp_short_b[p['knob']]} {p['t1']:.1f}%", (p["dc"], p["t1"]),
                 off, ha=ha, col=AMBER_DARK, bold=True, fs=6.8, leader=True)
    e75 = next((p for p in ec if p["knob"] == "l075"), None)
    if e75 and "P4_EA75_R1" in spn:
        ea = spn["P4_EA75_R1"]
        ax_b.annotate("", xy=(ea["dc"], ea["t1"]), xytext=(e75["dc"], e75["t1"]),
                      arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1.7, shrinkA=8, shrinkB=11), zorder=11)
        _ann(ax_b, f"+{ea['t1'] - e75['t1']:.1f}pp Top-1", ((ea["dc"] + e75["dc"]) / 2, (ea["t1"] + e75["t1"]) / 2),
             (-4, -11), ha="center", col=AMBER_DARK, bold=True, fs=7.3)
    ax_b.set_xlim(0.28, 0.95)
    ax_b.set_ylim(-2.0, 99.0)
    ax_b.set_title("(b) Stronger Style Specificity", fontweight="bold", pad=8)
    ax_b.set_xlabel("DINO-C (Content Preservation) ↑", fontweight="bold")
    ax_b.set_ylabel("CSD Top-1 Accuracy (%) ↑", fontweight="bold")
    ax_b.grid(True, ls="--", lw=0.45, alpha=0.45)

    # Panel (c): Speed vs CSD Top-1 (%)
    ax_c.axvspan(10.0, 175.0, color="#ecfdf5", alpha=0.52, zorder=0)
    ax_c.axvline(10.0, color=FINAL_GRN, ls=":", lw=1.0, alpha=0.45, zorder=1)
    _draw_ext(ax_c, "ips", "t1", data["ext_front_c"], {
        "StyleGallery": ((6, 2), "left", False),
        "StyleShot": ((6, 2), "left", False),
        "StyleID": ((6, 1), "left", False),
        "Qwen-Img-2.1T": ((6, 5), "left", False),
        "Seedream 4.5": ((6, -5), "left", False),
        "StyTr2": ((6, 2), "left", False),
        "AesPA-Net": ((6, -2), "left", False),
        "SaMAM": ((-6, 2), "right", False),
        "CUT": ((-6, -5), "right", False),
        "Hist2Style": ((-6, 5), "right", False),
    })
    _draw_ours(ax_c, "ips", "t1", data["ours_front_c"], speed_panel=True)
    pc_150 = [x for x in pc if x["knob"] == "s150"][0]
    pc_100 = [x for x in pc if x["knob"] == "s100"][0]
    pc_085 = [x for x in pc if x["knob"] == "s085"][0]
    ec_100 = [x for x in ec if x["knob"] == "l100"][0]
    ec_065 = [x for x in ec if x["knob"] == "l065"][0]
    _ann(ax_c, f"P 1.50 ({pc_150['t1']:.1f}%)", (pc_150["ips"], pc_150["t1"]), (6, 0), ha="left", col=FINAL_DARK, bold=True, fs=7.0)
    _ann(ax_c, f"s=1.00 ({pc_100['t1']:.1f}%)", (pc_100["ips"], pc_100["t1"]), (-7, 3), ha="right", col=FINAL_DARK, bold=True, fs=7.0)
    _ann(ax_c, f"s=0.85 ({pc_085['t1']:.1f}%)", (pc_085["ips"], pc_085["t1"]), (6, -3), ha="left", col=FINAL_DARK, bold=True, fs=6.9)
    _ann(ax_c, f"E-Core 1.00\n({ec_100['t1']:.1f}%)", (ec_100["ips"], ec_100["t1"]), (7, 5), ha="left", col=TEAL_DARK, bold=True, fs=7.1)
    _ann(ax_c, f"E 0.65 ({ec_065['t1']:.1f}%)", (ec_065["ips"], ec_065["t1"]), (7, -1), ha="left", col=TEAL_DARK, bold=True, fs=7.0)
    if v36:
        v_top = max(v36, key=lambda x: x["t1"])
        v_t50 = [x for x in v36 if x["knob"] == "t50"][0]
        _ann(ax_c, f"V36 t00 ({v_top['t1']:.1f}%)", (v_top["ips"], v_top["t1"]), (-7, 2), ha="right", col=AMBER_DARK, bold=True, fs=6.8)
        _ann(ax_c, f"V36 t50 ({v_t50['t1']:.1f}%)", (v_t50["ips"], v_t50["t1"]), (-7, -3), ha="right", col=AMBER_DARK, bold=True, fs=6.8)
    v36_b1 = float(data.get("v36_speed", {}).get("b1_ips", 7.84))
    r3060 = data.get("rtx3060") or {}
    spd3 = r3060.get("speeds") or {}
    if r3060.get("opt_p") and r3060.get("opt_e"):
        p_opt = r3060["opt_p"]
        e_opt = r3060["opt_e"]
        p_fast = r3060.get("fast5_p") or []
        ax_c.plot([p_opt[0]["ips"], p_opt[-1]["ips"]], [min(x["t1"] for x in p_opt), max(x["t1"] for x in p_opt)],
                  ":", color="#2563eb", lw=1.9, alpha=0.88, zorder=7)
        ax_c.scatter([x["ips"] for x in p_opt], [x["t1"] for x in p_opt],
                     marker="s", s=26, c="#3b82f6", edgecolors="#1e3a8a", lw=0.75, zorder=8)
        ax_c.scatter([x["ips"] for x in e_opt], [x["t1"] for x in e_opt],
                     marker="d", s=28, c="#06b6d4", edgecolors="#155e75", lw=0.75, zorder=8)
        if p_fast:
            ax_c.scatter([x["ips"] for x in p_fast], [x["t1"] for x in p_fast],
                         marker="^", s=28, c="#ec4899", edgecolors="#831843", lw=0.75, zorder=8)
        p3060_125 = [x for x in p_opt if x["knob"] == "s125"] or [p_opt[-2]]
        _ann(ax_c, f"3060 Opt P\n({p_opt[0]['ips']:.2f} img/s)", (p3060_125[0]["ips"], p3060_125[0]["t1"]),
             (-7, -1), ha="right", col="#1e3a8a", bold=True, fs=6.3)
        e3060_050 = [x for x in e_opt if x["knob"] == "l050"] or [e_opt[0]]
        _ann(ax_c, f"3060 Opt E\n({e_opt[0]['ips']:.2f})", (e3060_050[0]["ips"], e3060_050[0]["t1"]),
             (5, -16), ha="left", col="#155e75", bold=True, fs=6.3)
        if p_fast:
            f3060_150 = [x for x in p_fast if x["knob"] == "s150"] or [p_fast[-1]]
            _ann(ax_c, f"Fast-5 ({p_fast[0]['ips']:.2f})", (f3060_150[0]["ips"], f3060_150[0]["t1"]),
                 (-7, 2), ha="right", col="#9d174d", bold=True, fs=6.3)

    ax_c.set_xscale("log")
    ax_c.set_xlim(0.02, 175.0)
    ax_c.set_ylim(-2.0, 99.0)
    ax_c.set_title("(c) Real-Time Performance at Scale", fontweight="bold", pad=8)
    ax_c.set_xlabel("Cold-Start RGB->RGB Throughput (img/s, log) ↑", fontweight="bold")
    ax_c.set_ylabel("CSD Top-1 Accuracy (%) ↑", fontweight="bold")
    ax_c.grid(True, ls="--", lw=0.45, alpha=0.45)

    handles = [
        Line2D([0], [0], color=FINAL_DARK, ls="--", lw=1.7,
               label="Ours Closed-Set Pareto Frontier (P-Core ∪ E-Core)"),
        Line2D([0], [0], color=FINAL_GRN, marker="o", ms=6.0, lw=2.8, mfc=FINAL_GRN, mec=FINAL_DARK,
               label=f"Ours P-Core Final (Closed-Set, 44M, {data.get('v35_final_ips', 14.3):.1f} img/s)"),
        Line2D([0], [0], color=TEAL, marker="D", ms=5.6, lw=2.4, mfc=TEAL, mec=TEAL_DARK,
               label="Ours E-Core Original (Closed-Set 1-NFE, 33.1 img/s)"),
        Line2D([0], [0], color="none", marker="*", ms=8.6, mfc=AMBER, mec=AMBER_DARK,
               label="Sparse16 R1 best (1-step, full test750; latency n/m)"),
        Line2D([0], [0], color=AMBER, ls="-.", marker="v", ms=5.8, lw=2.2, mfc=AMBER, mec=AMBER_DARK,
               label=f"V36 CLEAVE-One (Open-Ref Core-5 Unseen, B1 {v36_b1:.2f} / B8 {data.get('v36_speed', {}).get('b8_ips', 14.05):.2f} img/s)"),
        Line2D([0], [0], color="#2563eb", ls=":", marker="s", ms=5, label="V36 Reference E-Core (Open-Ref, 4500 updates)"),
        Line2D([0], [0], color="#e11d48", ls=":", marker="P", ms=5, label="V36 Reference E+P (lambda=1; crosses: ablations)"),
        Line2D([0], [0], color="#2563eb", ls=":", marker="s", ms=5.0, lw=1.8, mfc="#3b82f6", mec="#1e3a8a",
               label=f"RTX 3060 Opt Host E2E (E B2 {spd3.get('opt_e_b2', 12.31):.2f} / P B4 {spd3.get('opt_p_b4', 5.49):.2f} / Fast-5 {spd3.get('fast5_p_b4', 6.51):.2f} img/s)"),
        Line2D([0], [0], color="none", marker="*", ms=9.2, mfc=HEAVY_PURPLE, mec="#3b0764", label="StyleGallery (30.4s)"),
        Line2D([0], [0], color="none", marker="^", ms=6.2, mfc="#8b5cf6", mec="#3b0764", label="Heavy Baselines (>1B, 5–25s)"),
        Line2D([0], [0], color="none", marker="s", ms=5.6, mfc=LIGHT_BLUE, mec="#075985", label="Lightweight Baselines (0.2–3.0s)"),
        Line2D([0], [0], color="none", marker="X", ms=6, mfc="#c026d3", mec="#701a75", label="R3 B3 / 3060 deployment (test750)"),
        Line2D([0], [0], color="none", marker="D", ms=5, mfc="#d97706", mec="#92400e", label="R3 B2 same-reference / SG rescore (separate RGB contract)"),
        Line2D([0], [0], color="none", marker="o", ms=5, mfc="#2563eb", mec="#1e3a8a", label="R3 archived StyTr2 / AesPA (separate RGB contract)"),
        Line2D([0], [0], color=SLATE_FRONT, ls="--", lw=1.6, label="External Pareto Frontier"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3,
               frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.0)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.71, bottom=0.14, wspace=0.25)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stem in ("cleave_pareto_triptych", "cleave_pareto_latest"):
        fig.savefig(FIG_DIR / f"{stem}.svg")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"Saved 1x3 Triptych SVG+PNG to {FIG_DIR}")


def save_ecore_training_curve(data: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    rows = data.get("v36_ecore_training", [])
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout="constrained")
    for axis, key, label, scale in zip(
        axes,
        ("dev_vgg_follow_2way", "dev_vgg_style_margin", "dev_gray_content_l1"),
        ("Seen-Dev reference follow (%)", "Seen-Dev style margin", "Seen-Dev gray content L1 (lower is better)"),
        (100.0, 1.0, 1.0),
    ):
        axis.plot([row["step"] for row in rows], [row[key] * scale for row in rows], "o-", color="#2563eb", ms=4)
        axis.set(xlabel="Optimizer updates", ylabel=label)
        axis.grid(alpha=0.25)
    fig.savefig(FIG_DIR / "v36_ecore_training.svg")
    plt.close(fig)


def build_interactive_html(data: dict[str, Any]) -> str:
    """Self-contained 1x3 Paper Triptych + Ablation/Holdout interactive HTML for html_render."""
    payload_json = json.dumps(data, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: var(--font-sans, system-ui, sans-serif);
  color: var(--foreground, #e2e8f0);
  padding: 0;
  margin: 0;
}}
.wrap {{ width: 100%; display: flex; flex-direction: column; gap: 8px; }}
.toolbar {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px; }}
.tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
.btn {{
  border: 1px solid var(--border, #334155);
  background: var(--secondary, #1e293b);
  color: var(--foreground, #e2e8f0);
  border-radius: var(--radius, 6px);
  padding: 4px 9px;
  font-size: 11px;
  cursor: pointer;
}}
.btn.active {{
  background: var(--primary, #3b82f6);
  color: var(--primary-foreground, #ffffff);
  border-color: var(--primary, #3b82f6);
  font-weight: 600;
}}
.card {{
  background: var(--card, #111827);
  border: 1px solid var(--border, #334155);
  border-radius: var(--radius, 8px);
  padding: 16px;
}}
.legend {{
  display: flex; flex-wrap: wrap; gap: 9px; margin-bottom: 6px; font-size: 10.5px; color: var(--muted-foreground, #cbd5e1);
}}
.lg-item {{ display: inline-flex; align-items: center; gap: 4px; }}
.swatch {{ width: 14px; height: 3px; display: inline-block; border-radius: 2px; }}
.info-bar {{
  font-family: var(--font-mono, monospace);
  font-size: 10.5px;
  color: var(--muted-foreground, #94a3b8);
  padding: 5px 8px;
  background: var(--muted, #0f172a);
  border-radius: var(--radius, 6px);
  margin-top: 6px;
  min-height: 24px;
}}
svg {{ width: 100%; height: auto; display: block; }}
.grid {{ stroke: var(--border, #334155); stroke-opacity: 0.45; stroke-width: 0.8; }}
.ax-lbl {{ fill: var(--muted-foreground, #94a3b8); font-size: 9.2px; }}
.ax-title {{ fill: var(--foreground, #e2e8f0); font-size: 9.8px; font-weight: 700; }}
.pt-lbl {{ fill: var(--foreground, #e2e8f0); font-size: 8.2px; font-weight: 600; paint-order: stroke; stroke: var(--card, #111827); stroke-width: 2.6px; stroke-linejoin: round; }}
.pt-sg {{ fill: #7c3aed; }}
.pt-ours {{ fill: #059669; }}
.pt-ec {{ fill: #0d9488; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="toolbar">
    <div class="tabs">
      <button class="btn active" data-view="triptych">论文三联图 (V35 闭集前沿 + V36 开放域 vs 外部)</button>
      <button class="btn" data-view="rtx3060">RTX 3060 实测优化 (Test750 + 吞吐)</button>
      <button class="btn" data-view="v36_one">V36 CLEAVE-One (全WikiArt Zero-DINO / I0–I2 消融)</button>
      <button class="btn" data-view="v36_training">Reference E-Core 训练充分性</button>
      <button class="btn" data-view="v35_final">V35 P0–P9 定型消融 (Stiefel / E+P)</button>
      <button class="btn" data-view="ablations">V34 各阶段 (Stage A–D)</button>
      <button class="btn" data-view="holdout">盲测 Holdout-750</button>
    </div>
  </div>
  <div class="card">
    <div class="legend" id="legend"></div>
    <svg id="chart" viewBox="0 0 960 300" preserveAspectRatio="xMidYMid meet"></svg>
    <div class="info-bar" id="info">悬停任意散点查看精确 DINO-C / DINO-S / CSD Top-1 / Cold Speed 数值。</div>
  </div>
</div>
<script>
const DATA = {payload_json};
const svg = document.getElementById("chart");
const info = document.getElementById("info");
const legendEl = document.getElementById("legend");
let curView = "triptych";

function el(tag, attrs, txt) {{
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  if (txt !== undefined) n.textContent = txt;
  return n;
}}

function drawPanel(ox, oy, pw, ph, spec) {{
  const {{x0, x1, y0, y1, xTicks, yTicks, xFmt, yFmt, logX, title, xLabel, yLabel, shade}} = spec;
  const sx = v => ox + ((logX ? (Math.log10(v) - Math.log10(x0)) / (Math.log10(x1) - Math.log10(x0)) : (v - x0) / (x1 - x0))) * pw;
  const sy = v => oy + ph - ((v - y0) / (y1 - y0)) * ph;

  if (shade) {{
    const xA = Math.max(ox, sx(shade[0])), xB = Math.min(ox + pw, sx(shade[1]));
    svg.appendChild(el("rect", {{x: xA, y: oy, width: Math.max(0, xB - xA), height: ph, fill: shade[2], opacity: 0.08}}));
  }}
  svg.appendChild(el("rect", {{x: ox, y: oy, width: pw, height: ph, fill: "none", stroke: "var(--border, #334155)"}}));
  svg.appendChild(el("text", {{x: ox + pw / 2, y: oy - 6, "text-anchor": "middle", class: "ax-title"}}, title));

  for (const t of xTicks) {{
    const px = sx(t);
    svg.appendChild(el("line", {{x1: px, y1: oy, x2: px, y2: oy + ph, class: "grid"}}));
    svg.appendChild(el("text", {{x: px, y: oy + ph + 12, "text-anchor": "middle", class: "ax-lbl"}}, xFmt ? xFmt(t) : t.toFixed(1)));
  }}
  for (const t of yTicks) {{
    const py = sy(t);
    svg.appendChild(el("line", {{x1: ox, y1: py, x2: ox + pw, y2: py, class: "grid"}}));
    svg.appendChild(el("text", {{x: ox - 4, y: py + 3, "text-anchor": "end", class: "ax-lbl"}}, yFmt ? yFmt(t) : t.toFixed(2)));
  }}
  svg.appendChild(el("text", {{x: ox + pw / 2, y: oy + ph + 26, "text-anchor": "middle", class: "ax-lbl"}}, xLabel));
  svg.appendChild(el("text", {{x: ox - 30, y: oy + ph / 2, "text-anchor": "middle", class: "ax-lbl", transform: `rotate(-90 ${{ox - 30}} ${{oy + ph / 2}})`}}, yLabel));
  return {{sx, sy, ox, oy, pw, ph}};
}}

function starPoints(cx, cy, rOut, rIn) {{
  const pts = [];
  for (let i = 0; i < 10; i++) {{
    const r = i % 2 === 0 ? rOut : rIn;
    const ang = -Math.PI / 2 + (i * Math.PI) / 5;
    pts.push(`${{(cx + r * Math.cos(ang)).toFixed(1)}},${{(cy + r * Math.sin(ang)).toFixed(1)}}`);
  }}
  return pts.join(" ");
}}

function triPoints(cx, cy, r) {{
  return `${{cx.toFixed(1)}},${{(cy - r).toFixed(1)}} ${{(cx - r * 0.9).toFixed(1)}},${{(cy + r * 0.75).toFixed(1)}} ${{(cx + r * 0.9).toFixed(1)}},${{(cy + r * 0.75).toFixed(1)}}`;
}}

function drawV36ECore(panel) {{
  for (const [key, color, label] of [["v36_ref_ecore", "#3b82f6", "Open-Ref E"], ["v36_dual", "#f43f5e", "Open-Ref E+P"], ["v36_ecore_ablation", "#f43f5e", "E+P ablation"]]) {{
    const points = (DATA[key] || []).filter(point => !panel.isSpeed || point.speed_measured);
    if (!points.length) continue;
    const xKey = panel.xKey || "dc", yKey = panel.yKey;
    if (!panel.isSpeed && key !== "v36_ecore_ablation") {{
      svg.appendChild(el("path", {{d: points.map((point, index) => `${{index ? "L" : "M"}}${{panel.sx(point[xKey])}},${{panel.sy(point[yKey])}}`).join(" "), fill: "none", stroke: color, "stroke-width": 1.8, "stroke-dasharray": "2,2"}}));
    }}
    for (const point of points) {{
      const cx = panel.sx(point[xKey]), cy = panel.sy(point[yKey]);
      const mark = key === "v36_ecore_ablation"
        ? el("path", {{d: `M${{cx-4}},${{cy-4}}l8,8m-8,0l8,-8`, stroke: color, "stroke-width": 1.6}})
        : el("rect", {{x: cx-3.5, y: cy-3.5, width: 7, height: 7, fill: color, stroke: "var(--foreground)", "stroke-width": 0.6}});
      mark.onmouseenter = () => {{ info.textContent = `[${{label}}] ${{point.knob}} C=${{point.dc.toFixed(4)}} S=${{point.ds.toFixed(4)}} Top1=${{point.t1.toFixed(2)}}% LPIPS=${{point.lpips.toFixed(4)}}`; }};
      svg.appendChild(mark);
    }}
  }}
}}

function renderV36Training() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.textContent = "4500 updates, random initialization; fixed 32-source Seen-Dev diagnostic. Training completion does not establish convergence.";
  const rows = DATA.v36_ecore_training || [];
  const specs = [
    ["dev_vgg_follow_2way", "Reference follow (%)", 100, 65, 76],
    ["dev_vgg_style_margin", "Style margin", 1, 0.029, 0.036],
    ["dev_gray_content_l1", "Content L1 (lower is better)", 1, 0.025, 0.038],
  ];
  specs.forEach(([key, title, scale, lo, hi], index) => {{
    const panel = drawPanel(48 + index*320, 24, 252, 230, {{x0: 0, x1: 4500, y0: lo, y1: hi, xTicks: [0, 1500, 3000, 4500], yTicks: [lo, (lo+hi)/2, hi], yFmt: value => value.toFixed(scale === 100 ? 1 : 3), title, xLabel: "Optimizer updates", yLabel: ""}});
    svg.appendChild(el("path", {{d: rows.map((row, position) => `${{position ? "L" : "M"}}${{panel.sx(row.step)}},${{panel.sy(row[key]*scale)}}`).join(" "), fill: "none", stroke: "#3b82f6", "stroke-width": 2}}));
    rows.forEach(row => {{
      const point = el("circle", {{cx: panel.sx(row.step), cy: panel.sy(row[key]*scale), r: 3.5, fill: "#3b82f6"}});
      point.onmouseenter = () => {{ info.textContent = `Step ${{row.step}} | ${{title}}: ${{(row[key]*scale).toFixed(scale === 100 ? 2 : 5)}}`; }};
      svg.appendChild(point);
    }});
  }});
}}

function renderTriptych() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#064e3b;border-top:1.5px dashed #10b981"></span><b>Ours Closed-Set Pareto (P-Core ∪ E-Core)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#059669"></span><b>Ours P-Core Final (44M, ${{DATA.v35_final_ips || 14.3}} img/s @ 4090)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#0d9488"></span><b>Ours E-Core Original (1-NFE, 33.1 img/s @ 4090)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#d97706"></span><b>Sparse16 R1 best (full test750)</b> · faint: all exploration arms</span>
    <span class="lg-item"><span class="swatch" style="background:#d97706"></span><b>V36 CLEAVE-One (Open-Ref 1-Shot Core-5 Unseen, B1 ${{(DATA.v36_speed||{{}}).b1_ips||7.84}} / B8 ${{(DATA.v36_speed||{{}}).b8_ips||14.05}} img/s)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#3b82f6"></span>V36 Open-Ref E (4500 updates)</span>
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>V36 Open-Ref E+P (crosses: ablations)</span>
    <span class="lg-item"><span class="swatch" style="background:#7c3aed"></span><b>StyleGallery / Heavy (&gt;1B)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#0284c7"></span><b>Light Baselines (0.2–3.0s)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#c026d3"></span>R3 3060 verified test750 points</span>
    <span class="lg-item"><span class="swatch" style="background:#d97706"></span>R3 B2 same-reference / SG rescore · separate RGB contract</span>
    <span class="lg-item"><span class="swatch" style="background:#2563eb"></span>R3 archived RGB StyTr2 / AesPA (new evaluator contract)</span>
    <span class="lg-item"><span class="swatch" style="background:#64748b"></span>External Pareto</span>
  `;
  const panels = [
    {{ox: 44,  oy: 22, pw: 264, ph: 242, x0: 0.28, x1: 0.95, y0: 0.35, y1: 0.618, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0.35, 0.40, 0.45, 0.50, 0.55, 0.60], title: "(a) Full-Spectrum Quality Control", xLabel: "DINO-C ↑", yLabel: "DINO-S ↑", shade: [0.65, 0.95, "#10b981"], xKey: "dc", yKey: "ds", extFront: DATA.ext_front_a, oursFront: DATA.ours_front_a}},
    {{ox: 368, oy: 22, pw: 264, ph: 242, x0: 0.28, x1: 0.95, y0: 0.0,  y1: 99.0,  xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0, 20, 40, 60, 80], yFmt: v => v + "%", title: "(b) Stronger Style Specificity", xLabel: "DINO-C ↑", yLabel: "CSD Top-1 (%) ↑", shade: [0.65, 0.95, "#10b981"], xKey: "dc", yKey: "t1", extFront: DATA.ext_front_b, oursFront: DATA.ours_front_b}},
    {{ox: 690, oy: 22, pw: 256, ph: 242, x0: 0.02, x1: 175.0, y0: 0.0, y1: 99.0, logX: true, xTicks: [0.1, 1, 10, 100], xFmt: v => v < 1 ? v.toFixed(1) : v.toFixed(0), yTicks: [0, 20, 40, 60, 80], yFmt: v => v + "%", title: "(c) Real-Time Performance at Scale", xLabel: "Cold RGB->RGB Throughput (img/s, log) ↑", yLabel: "CSD Top-1 (%) ↑", shade: [10.0, 175.0, "#10b981"], xKey: "ips", yKey: "t1", extFront: DATA.ext_front_c, oursFront: DATA.ours_front_c, isSpeed: true}},
  ];

  const pc = DATA.ours_pcore || [];
  const ec = DATA.ours_ecore || [];
  const v36 = DATA.v36_i2 || [];
  const extOffs = {{
    "ds": {{"StyleGallery": [6, 2, "start"], "StyleShot": [6, 7, "start"], "StyleID": [6, 2, "start"], "Qwen-Img-2.1T": [-6, 10, "end"], "AesPA-Net": [-6, -2, "end"], "StyTr2": [-6, 2, "end"], "Seedream 4.5": [-6, 10, "end"], "SaMAM": [-6, -2, "end"], "CUT": [7, -4, "start"], "Hist2Style": [-7, 7, "end"]}},
    "t1": {{"StyleGallery": [-6, 7, "end"], "StyleShot": [6, 2, "start"], "StyleID": [6, 2, "start"], "Qwen-Img-2.1T": [-6, -6, "end"], "AesPA-Net": [-6, 3, "end"], "StyTr2": [-6, 5, "end"], "Seedream 4.5": [0, 11, "middle"], "SaMAM": [-6, -3, "end"], "CUT": [7, 2, "start"], "Hist2Style": [-7, -5, "end"]}},
    "spd": {{"StyleGallery": [6, 2, "start"], "StyleShot": [6, 2, "start"], "StyleID": [6, 2, "start"], "Qwen-Img-2.1T": [6, -4, "start"], "Seedream 4.5": [6, 7, "start"], "StyTr2": [6, -1, "start"], "AesPA-Net": [6, 3, "start"], "SaMAM": [-6, -1, "end"], "CUT": [-6, 5, "end"], "Hist2Style": [-6, -3, "end"]}},
  }};

  for (const sp of panels) {{
    const p = drawPanel(sp.ox, sp.oy, sp.pw, sp.ph, sp);
    const {{sx, sy}} = p;
    const {{xKey, yKey}} = sp;
    const offMap = sp.isSpeed ? extOffs.spd : extOffs[yKey];

    if (!sp.isSpeed) {{
      for (const d of (DATA.sparse16_all || [])) {{
        if ((DATA.sparse16_exploration || []).some(h => h.knob === d.knob)) continue;
        const cx = sx(d[xKey]), cy = sy(d[yKey]);
        const mark = el("path", {{d:`M ${{cx-3.2}} ${{cy-3.2}} L ${{cx+3.2}} ${{cy+3.2}} M ${{cx+3.2}} ${{cy-3.2}} L ${{cx-3.2}} ${{cy+3.2}}`, fill:"none", stroke:"#d97706", "stroke-width":1.0}});
        mark.setAttribute("opacity", 0.26);
        mark.onmouseenter = () => {{ info.textContent = `[Sparse16 exploration · ${{d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% LP=${{d.lpips.toFixed(4)}}; latency not measured`; }};
        svg.appendChild(mark);
      }}
      for (const d of (DATA.sparse16_exploration || [])) {{
        const cx = sx(d[xKey]), cy = sy(d[yKey]);
        const mark = el("path", {{d:`M ${{cx}} ${{cy-6.5}} L ${{cx+1.9}} ${{cy-2}} L ${{cx+6.5}} ${{cy}} L ${{cx+1.9}} ${{cy+2}} L ${{cx}} ${{cy+6.5}} L ${{cx-1.9}} ${{cy+2}} L ${{cx-6.5}} ${{cy}} L ${{cx-1.9}} ${{cy-2}} Z`, fill:"#d97706", stroke:"#78350f", "stroke-width":0.9}});
        mark.onmouseenter = () => {{ info.textContent = `[Sparse16 R1 best · ${{d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% LP=${{d.lpips.toFixed(4)}}; latency not measured`; }};
        svg.appendChild(mark);
      }}
    }}

    drawV36ECore({{...sp, ...p}});

    // Complete R3 deployment measurements; incomplete or unbenchmarked arms
    // are excluded by collect_triptych_data and the verification manifest.
    for (const d of (DATA.r3_points || []).filter(point => !sp.isSpeed || (point.ips && point.ips > 0))) {{
      const cx = sx(d[sp.isSpeed ? "ips" : xKey]), cy = sy(d[yKey]);
      const matchedRef = d.branch === "r3_matched_reference";
      const rescored = d.branch === "r3_baseline_rescore";
      const mark = matchedRef
        ? el("polygon", {{points:`${{cx}},${{cy-5}} ${{cx+5}},${{cy}} ${{cx}},${{cy+5}} ${{cx-5}},${{cy}}`, fill:"#d97706", stroke:"#92400e"}})
        : rescored
          ? el("circle", {{cx, cy, r:4.2, fill:"#2563eb", stroke:"#1e3a8a"}})
          : el("path", {{d:`M${{cx-5}},${{cy-5}}L${{cx+5}},${{cy+5}}M${{cx+5}},${{cy-5}}L${{cx-5}},${{cy+5}}`, stroke:"#c026d3", "stroke-width":2.1}});
      mark.onmouseenter = () => {{ info.textContent = `[R3 Cross600] ${{d.label}} C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% Speed=${{d.ips ? d.ips.toFixed(2) + " img/s" : "not measured"}}${{d.evaluation_contract ? " | " + d.evaluation_contract : ""}}`; }};
      svg.appendChild(mark);
    }}

    // External frontier dashed
    svg.appendChild(el("path", {{d: sp.extFront.map((b, i) => `${{i ? "L" : "M"}}${{sx(b[xKey]).toFixed(1)}},${{sy(b[yKey]).toFixed(1)}}`).join(" "), fill: "none", stroke: "#64748b", "stroke-width": 1.5, "stroke-dasharray": "4,3", opacity: 0.88}}));

    // Prominent External Baselines (original colors)
    for (const b of DATA.external) {{
      const cx = sx(b[xKey]), cy = sy(b[yKey]);
      let mark;
      if (b.short === "StyleGallery") {{
        mark = el("polygon", {{points: starPoints(cx, cy, 7.2, 3.2), fill: "#7c3aed", stroke: "#ffffff", "stroke-width": 0.9}});
      }} else if (b.tier === "heavy") {{
        mark = el("polygon", {{points: triPoints(cx, cy, 4.8), fill: "#8b5cf6", stroke: "#ffffff", "stroke-width": 0.75}});
      }} else {{
        mark = el("rect", {{x: cx - 3.9, y: cy - 3.9, width: 7.8, height: 7.8, fill: "#0284c7", stroke: "#ffffff", "stroke-width": 0.75}});
      }}
      mark.onmouseenter = () => {{ info.textContent = `[External · ${{b.tier}}] ${{b.name}} | C=${{b.dc.toFixed(4)}} S=${{b.ds.toFixed(4)}} Top1=${{b.t1.toFixed(2)}}% Speed=${{b.ips}} img/s`; }};
      svg.appendChild(mark);
      const showLbl = !sp.isSpeed || ["StyleGallery", "StyleShot", "StyleID", "StyTr2", "Seedream 4.5", "AesPA-Net", "Hist2Style"].includes(b.short);
      if (showLbl && offMap && offMap[b.short]) {{
        const [dx, dy, anc] = offMap[b.short];
        const cls = b.short === "StyleGallery" ? "pt-lbl pt-sg" : "pt-lbl";
        svg.appendChild(el("text", {{x: cx + dx, y: cy + dy, "text-anchor": anc, class: cls}}, b.short));
      }}
    }}

    // Combined Ours Pareto Envelope
    if (sp.oursFront && sp.oursFront.length) {{
      const fd = sp.oursFront.map((d, i) => `${{i ? "L" : "M"}}${{sx(d[xKey]).toFixed(1)}},${{sy(d[yKey]).toFixed(1)}}`).join(" ");
      svg.appendChild(el("path", {{d: fd, fill: "none", stroke: "#10b981", "stroke-width": 5.0, opacity: 0.22, "stroke-linecap": "round"}}));
      svg.appendChild(el("path", {{d: fd, fill: "none", stroke: "#064e3b", "stroke-width": 1.6, "stroke-dasharray": "4,3"}}));
    }}

    // E-Core curve + diamonds
    if (ec.length) {{
      if (!sp.isSpeed) {{
        svg.appendChild(el("path", {{d: ec.map((d, i) => `${{i ? "L" : "M"}}${{sx(d[xKey]).toFixed(1)}},${{sy(d[yKey]).toFixed(1)}}`).join(" "), fill: "none", stroke: "#0d9488", "stroke-width": 2.3}}));
      }} else {{
        svg.appendChild(el("line", {{x1: sx(ec[0][xKey]), y1: sy(Math.min(...ec.map(x => x[yKey]))), x2: sx(ec[0][xKey]), y2: sy(Math.max(...ec.map(x => x[yKey]))), stroke: "#0d9488", "stroke-width": 2.3}}));
      }}
      for (const d of ec) {{
        const cx = sx(d[xKey]), cy = sy(d[yKey]);
        const pt = el("rect", {{x: cx - 3.5, y: cy - 3.5, width: 7, height: 7, fill: "#0d9488", stroke: "#ffffff", "stroke-width": 0.8, transform: `rotate(45 ${{cx}} ${{cy}})`}});
        pt.onmouseenter = () => {{ info.textContent = `[Ours E-Core 1-NFE ${{d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% LP=${{d.lpips}} Same=${{d.same}}% Speed=${{d.ips}} img/s`; }};
        svg.appendChild(pt);
        if (sp.isSpeed && d.knob === "l100") {{
          svg.appendChild(el("text", {{x: cx + 6, y: cy - 2, "text-anchor": "start", class: "pt-lbl pt-ec"}}, `E 1.00 (${{d.t1.toFixed(1)}}%)`));
        }}
      }}
    }}

    // P-Core curve + circles
    if (pc.length) {{
      if (!sp.isSpeed) {{
        svg.appendChild(el("path", {{d: pc.map((d, i) => `${{i ? "L" : "M"}}${{sx(d[xKey]).toFixed(1)}},${{sy(d[yKey]).toFixed(1)}}`).join(" "), fill: "none", stroke: "#059669", "stroke-width": 2.7}}));
      }} else {{
        svg.appendChild(el("line", {{x1: sx(pc[0][xKey]), y1: sy(Math.min(...pc.map(x => x[yKey]))), x2: sx(pc[0][xKey]), y2: sy(Math.max(...pc.map(x => x[yKey]))), stroke: "#059669", "stroke-width": 2.7}}));
      }}
      for (const d of pc) {{
        const cx = sx(d[xKey]), cy = sy(d[yKey]);
        const dot = el("circle", {{cx, cy, r: 4.1, fill: "#10b981", stroke: "#064e3b", "stroke-width": 0.9}});
        dot.onmouseenter = () => {{ info.textContent = `[Ours P-Core Final ${{d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% LP=${{d.lpips}} Same=${{d.same}}% Speed=${{d.ips}} img/s (4090)`; }};
        svg.appendChild(dot);
        if (!sp.isSpeed && ["s075", "s100", "s150"].includes(d.knob)) {{
          const lbl = "s=" + d.knob[1] + "." + d.knob.slice(2);
          let dx = 5, dy = -6, anc = "start";
          if (d.knob === "s150" && yKey === "t1") {{ dx = 0; dy = 12; anc = "middle"; }}
          else if (d.knob === "s100" && yKey === "ds") {{ dx = -6; dy = 10; anc = "end"; }}
          svg.appendChild(el("text", {{x: cx + dx, y: cy + dy, "text-anchor": anc, class: "pt-lbl pt-ours"}}, lbl));
        }} else if (sp.isSpeed && ["s150", "s100"].includes(d.knob)) {{
          const lbl = d.knob === "s150" ? `P 1.50 (${{d.t1.toFixed(1)}}%)` : `s=1.00 (${{d.t1.toFixed(1)}}%)`;
          svg.appendChild(el("text", {{x: cx - 6, y: cy + 3, "text-anchor": "end", class: "pt-lbl pt-ours"}}, lbl));
        }}
      }}
    }}

    // V36 CLEAVE-One (Open-Ref Unseen Core-5)
    if (v36.length) {{
      if (!sp.isSpeed) {{
        svg.appendChild(el("path", {{d: v36.map((d, i) => `${{i ? "L" : "M"}}${{sx(d[xKey]).toFixed(1)}},${{sy(d[yKey]).toFixed(1)}}`).join(" "), fill: "none", stroke: "#d97706", "stroke-width": 2.2, "stroke-dasharray": "5,2,1.5,2"}}));
      }} else {{
        svg.appendChild(el("line", {{x1: sx(v36[0][xKey]), y1: sy(Math.min(...v36.map(x => x[yKey]))), x2: sx(v36[0][xKey]), y2: sy(Math.max(...v36.map(x => x[yKey]))), stroke: "#d97706", "stroke-width": 2.2, "stroke-dasharray": "5,2,1.5,2"}}));
      }}
      for (const d of v36) {{
        const cx = sx(d[xKey]), cy = sy(d[yKey]);
        const tri = el("polygon", {{points: `${{cx.toFixed(1)}},${{(cy + 4.8).toFixed(1)}} ${{(cx - 4.5).toFixed(1)}},${{(cy - 3.6).toFixed(1)}} ${{(cx + 4.5).toFixed(1)}},${{(cy - 3.6).toFixed(1)}}`, fill: "#f59e0b", stroke: "#78350f", "stroke-width": 0.9}});
        tri.onmouseenter = () => {{ info.textContent = `[V36 CLEAVE-One Open-Ref I2 ${{d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% Causal=${{d.causal >= 0 ? "+" : ""}}${{d.causal.toFixed(2)}}pp Same150=${{d.same}}% LP=${{d.lpips}} B1=${{d.ips}} img/s`; }};
        svg.appendChild(tri);
        if (!sp.isSpeed && ["t00", "t50", "t80"].includes(d.knob)) {{
          const dx = (yKey === "t1" && d.knob === "t50") ? -5 : 4;
          const dy = yKey === "ds" ? -7 : (d.knob === "t00" ? -8 : (d.knob === "t50" ? -8 : 11));
          const anc = (yKey === "t1" && d.knob === "t50") ? "end" : "start";
          svg.appendChild(el("text", {{x: cx + dx, y: cy + dy, "text-anchor": anc, class: "pt-lbl", style: "fill:#f59e0b"}}, `τ=${{d.tau0.toFixed(2).replace(/0$/, "").replace(/\\.$/, "")}}`));
        }} else if (sp.isSpeed && ["t00", "t50"].includes(d.knob)) {{
          svg.appendChild(el("text", {{x: cx - 5, y: cy + 3, "text-anchor": "end", class: "pt-lbl", style: "fill:#f59e0b"}}, `V36 ${{d.knob}} (${{d.t1.toFixed(1)}}%)`));
        }}
      }}
    }}
  }}
}}

function renderV36One() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#f59e0b"></span><b>V36 I2 (Full Ref-A3 Chroma+Luma, τ0=0.00–0.80)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#3b82f6"></span>V36 Reference E (4500 updates)</span>
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>V36 Reference E+P (crosses: ablations)</span>
    <span class="lg-item"><span class="swatch" style="background:#38bdf8"></span>V36 I1 (Chroma-Only A3, τ0=0.50/0.65)</span>
    <span class="lg-item"><span class="swatch" style="background:#94a3b8"></span>V36 I0 (Raw Src Start, τ0=0.50/0.65)</span>
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>V35 CLEAVE-One O3 (Swapped Old)</span>
    <span class="lg-item"><span class="swatch" style="background:#7c3aed"></span>External Open-Ref Baselines</span>
  `;
  const spL = drawPanel(50, 22, 410, 242, {{x0: 0.30, x1: 0.96, y0: 0.35, y1: 0.59, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0.35, 0.40, 0.45, 0.50, 0.55], title: "(a) V36 Open-Ref: DINO-C vs DINO-S", xLabel: "DINO-C ↑", yLabel: "DINO-S ↑"}});
  const spR = drawPanel(520, 22, 415, 242, {{x0: 0.30, x1: 0.96, y0: 0.0, y1: 68.0, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0, 15, 30, 45, 60], yFmt: v => v + "%", title: "(b) V36 Open-Ref: DINO-C vs CSD Top-1 (%)", xLabel: "DINO-C ↑", yLabel: "CSD Top-1 (%) ↑"}});
  drawV36ECore({{...spL, yKey: "ds"}});
  drawV36ECore({{...spR, yKey: "t1"}});
  for (const b of (DATA.external || []).filter(x => x.dc >= 0.30 && x.dc <= 0.90)) {{
    for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
      const cx = sp.sx(b.dc), cy = sp.sy(b[yK]);
      const mk = el("rect", {{x: cx - 3.4, y: cy - 3.4, width: 6.8, height: 6.8, fill: "#7c3aed", opacity: 0.75}});
      mk.onmouseenter = () => {{ info.textContent = `[External] ${{b.name}} | C=${{b.dc.toFixed(4)}} S=${{b.ds.toFixed(4)}} Top1=${{b.t1.toFixed(2)}}%`; }};
      svg.appendChild(mk);
      if (["StyleGallery", "StyleShot", "StyleID", "StyTr2", "Seedream 4.5"].includes(b.short)) {{
        svg.appendChild(el("text", {{x: cx + 5, y: cy + 3, class: "pt-lbl", style: "fill:#a78bfa"}}, b.short));
      }}
    }}
  }}
  const curves = [
    ["V35 O3", DATA.v35_o3 || [], "#f43f5e", "4,3"],
    ["V36 I0 (No A3)", DATA.v36_i0 || [], "#94a3b8", "3,2"],
    ["V36 I1 (Chroma A3)", DATA.v36_i1 || [], "#38bdf8", "4,2"],
    ["V36 I2 (Full A3)", DATA.v36_i2 || [], "#f59e0b", ""],
  ];
  for (const [name, pts, col, dash] of curves) {{
    if (!pts.length) continue;
    for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
      svg.appendChild(el("path", {{d: pts.map((d, i) => `${{i ? "L" : "M"}}${{sp.sx(d.dc).toFixed(1)}},${{sp.sy(d[yK]).toFixed(1)}}`).join(" "), fill: "none", stroke: col, "stroke-width": name.includes("I2") ? 2.8 : 2.0, ...(dash ? {{"stroke-dasharray": dash}} : {{}})}}));
      for (const d of pts) {{
        const cx = sp.sx(d.dc), cy = sp.sy(d[yK]);
        const c = el("circle", {{cx, cy, r: name.includes("I2") ? 4.4 : 3.6, fill: col, stroke: "#0f172a", "stroke-width": 0.8}});
        c.onmouseenter = () => {{ info.textContent = `[${{name}} ${{d.arm || d.knob}}] C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% Causal=${{d.causal >= 0 ? "+" : ""}}${{(d.causal||0).toFixed(2)}}pp`; }};
        svg.appendChild(c);
        const tag = d.knob || d.arm || "";
        if (name.includes("V36")) {{
          svg.appendChild(el("text", {{x: cx + 5, y: cy - 5, class: "pt-lbl", style: `fill:${{col}}`}}, `${{name.split(" ")[1]}} ${{tag}}`));
        }}
      }}
    }}
  }}
}}

function renderV35Final() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#10b981"></span><b>CLEAVE V35 Final (Stiefel+E+A3+P+S10B, s0.60–1.50)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#f97316"></span>P9 Unified-58M (Shared Single Backbone, Self-EP)</span>
    <span class="lg-item"><span class="swatch" style="background:#a855f7"></span>Q3 Stiefel+0%PC</span>
    <span class="lg-item"><span class="swatch" style="background:#3b82f6"></span>Q1 Whiten-32</span>
    <span class="lg-item"><span class="swatch" style="background:#14b8a6"></span>E-only (1-NFE A0)</span>
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>P-only (Src+A3)</span>
  `;
  const spL = drawPanel(50, 22, 410, 242, {{x0: 0.32, x1: 0.94, y0: 0.38, y1: 0.61, xTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0.40, 0.45, 0.50, 0.55, 0.60], title: "(a) P3/P4/P7/P9 Attribution: DINO-C vs DINO-S", xLabel: "DINO-C ↑", yLabel: "DINO-S ↑"}});
  const spR = drawPanel(520, 22, 415, 242, {{x0: 0.32, x1: 0.94, y0: 0.0, y1: 96.0, xTicks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0, 20, 40, 60, 80], yFmt: v => v + "%", title: "(b) P3/P4/P7/P9 Attribution: DINO-C vs CSD Top-1 (%)", xLabel: "DINO-C ↑", yLabel: "CSD Top-1 (%) ↑"}});
  const p3 = DATA.p3_curves || {{}}, p4 = DATA.p4_curves || {{}};
  const curves = [
    ["P9 P-only (Src+A3)", DATA.p9_ponly_a3 && DATA.p9_ponly_a3.length ? DATA.p9_ponly_a3 : (DATA.v35_ponly || []), "#f43f5e", "3,2"],
    ["P9 E-only (1-NFE A0)", DATA.v35_eonly || [], "#14b8a6", "4,2"],
    ["P9 Unified-58M (Shared 58.04M Self-EP)", (DATA.p9_u58_self || []).filter(d => d.knob !== "tau0"), "#f97316", ""],
    ["P3 Q1 (Whiten-32 + 15%PC)", p3.P3_Q1_whiten_poolc || [], "#3b82f6", "4,3"],
    ["P3 Q3 (Stiefel + 0%PC)", p3.P3_Q3_stiefel_nopc || [], "#a855f7", ""],
    ["P4 R0 (Seed-2 Stiefel)", p4.P4_R0_stiefel_seed2 || [], "#f59e0b", "2,2"],
    ["V35 Final (CLEAVE E+P+Calib s0.60-1.50)", (DATA.v35_final || []).filter(d => d.knob !== "tau0"), "#10b981", ""],
  ];
  for (const [name, pts, col, dash] of curves) {{
    if (!pts.length) continue;
    for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
      const p = pts.filter(d => d.dc >= 0.32 && d.dc <= 0.94);
      svg.appendChild(el("path", {{d: p.map((d, i) => `${{i ? "L" : "M"}}${{sp.sx(d.dc).toFixed(1)}},${{sp.sy(d[yK]).toFixed(1)}}`).join(" "), fill: "none", stroke: col, "stroke-width": name.includes("Final") ? 2.9 : 1.9, ...(dash ? {{"stroke-dasharray": dash}} : {{}})}}));
      for (const d of p) {{
        const c = el("circle", {{cx: sp.sx(d.dc), cy: sp.sy(d[yK]), r: name.includes("Final") ? 4.2 : 3.2, fill: col, stroke: "#0f172a", "stroke-width": 0.7}});
        c.onmouseenter = () => {{ info.textContent = `[${{name}}] ${{d.knob}} | C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% CLIP-S=${{(d.clip||0).toFixed(4)}} Same=${{d.same}}%`; }};
        svg.appendChild(c);
      }}
    }}
  }}
}}

function renderAblations() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>V34 Winner (44M C2+A3)</span>
    <span class="lg-item"><span class="swatch" style="background:#eab308"></span>V34 D_merged (44M+A3 Bridge Retrain)</span>
    <span class="lg-item"><span class="swatch" style="background:#10b981"></span>V34 C2 (44M+Q32)</span>
    <span class="lg-item"><span class="swatch" style="background:#a855f7"></span>V33/V34 S2 (32x32 Joint)</span>
    <span class="lg-item"><span class="swatch" style="background:#f97316"></span>V34 B2 (Inst 1101-D+Tex)</span>
    <span class="lg-item"><span class="swatch" style="background:#ec4899"></span>V34 Stage A (A3 Zero-Train)</span>
  `;
  const spL = drawPanel(48, 22, 415, 242, {{x0: 0.28, x1: 0.78, y0: 0.44, y1: 0.61, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7], yTicks: [0.45, 0.50, 0.55, 0.60], title: "(a) Stage A-D Curves: DINO-C vs DINO-S", xLabel: "DINO-C ↑", yLabel: "DINO-S ↑"}});
  const spR = drawPanel(520, 22, 415, 242, {{x0: 0.28, x1: 0.78, y0: 30, y1: 96, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7], yTicks: [40, 60, 80], yFmt: v => v + "%", title: "(b) Stage A-D Curves: DINO-C vs CSD Top-1 (%)", xLabel: "DINO-C ↑", yLabel: "CSD Top-1 (%) ↑"}});
  const curves = [
    ["V34 B2 (Inst 1101-D+Tex)", DATA.stage_b.B2_inst_tex1101 || [], "#f97316", ""],
    ["V33 P2_S2 (Frozen 22M+S2)", DATA.v33_s2 || [], "#a855f7", "4,3"],
    ["V34 C2 (44M + Q32)", DATA.v34_c2 || [], "#10b981", ""],
    ["V34 D_merged (44M+A3 Bridge)", DATA.v34_d_merged || [], "#eab308", "4,3"],
    ["V34 Winner (44M C2 + A3 Start)", DATA.v34_winner || [], "#f43f5e", ""],
  ];
  for (const [name, pts, col, dash] of curves) {{
    if (!pts.length) continue;
    for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
      const p = pts.filter(d => d.dc >= 0.28 && d.dc <= 0.78);
      svg.appendChild(el("path", {{d: p.map((d, i) => `${{i ? "L" : "M"}}${{sp.sx(d.dc).toFixed(1)}},${{sp.sy(d[yK]).toFixed(1)}}`).join(" "), fill: "none", stroke: col, "stroke-width": name.includes("Winner") ? 2.8 : 1.9, ...(dash ? {{"stroke-dasharray": dash}} : {{}})}}));
      for (const d of p) {{
        const c = el("circle", {{cx: sp.sx(d.dc), cy: sp.sy(d[yK]), r: 3.6, fill: col}});
        c.onmouseenter = () => {{ info.textContent = `${{name}} [${{d.knob}}] | C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}%`; }};
        svg.appendChild(c);
      }}
    }}
  }}
  for (const a of DATA.stage_a) {{
    if (a.mode === "A3" || a.mode === "A0") {{
      const col = a.mode === "A3" ? "#ec4899" : "#94a3b8";
      for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
        const c = el("rect", {{x: sp.sx(a.dc) - 3.5, y: sp.sy(a[yK]) - 3.5, width: 7, height: 7, fill: col, transform: `rotate(45 ${{sp.sx(a.dc)}} ${{sp.sy(a[yK])}})`}});
        c.onmouseenter = () => {{ info.textContent = `Stage A (${{a.label}}) | C=${{a.dc.toFixed(4)}} S=${{a.ds.toFixed(4)}} Top1=${{a.t1.toFixed(2)}}% Min_S=${{a.min_s}}`; }};
        svg.appendChild(c);
      }}
    }}
  }}
}}

function renderHoldout() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#10b981"></span><b>V35 Final (Seed-1) &amp; Seed-2 R0</b></span>
    <span class="lg-item"><span class="swatch" style="background:#f43f5e"></span>V34 Uncalibrated (44M C2+A3)</span>
    <span class="lg-item"><span class="swatch" style="background:#3b82f6"></span>V32 Baseline (22M)</span>
    <span class="lg-item"><span class="swatch" style="background:#eab308"></span>V34 D_merged</span>
    <span class="lg-item">150 Holdout Sources x 5 Targets (0 painting overlap)</span>
  `;
  const spL = drawPanel(52, 22, 410, 242, {{x0: 0.53, x1: 0.73, y0: 0.50, y1: 0.58, xTicks: [0.55, 0.60, 0.65, 0.70], yTicks: [0.51, 0.53, 0.55, 0.57], title: "(a) Holdout-750 Blind Split: DINO-C vs DINO-S", xLabel: "Holdout DINO-C ↑", yLabel: "Holdout DINO-S ↑"}});
  const spR = drawPanel(520, 22, 415, 242, {{x0: 0.53, x1: 0.73, y0: 38, y1: 72, xTicks: [0.55, 0.60, 0.65, 0.70], yTicks: [40, 50, 60, 70], yFmt: v => v + "%", title: "(b) Holdout-750 Blind Split: DINO-C vs CSD Top-1 (%)", xLabel: "Holdout DINO-C ↑", yLabel: "Holdout CSD Top-1 (%) ↑"}});
  const cols = {{V32_s085: "#3b82f6", V32_s100: "#3b82f6", D_merged_s085: "#eab308", D_merged_s100: "#eab308", C2_A3_s085: "#f43f5e", C2_A3_s100: "#f43f5e", V35_Final_s085: "#10b981", V35_Final_s100: "#10b981", V35_Seed2_s085: "#059669", V35_Seed2_s100: "#059669"}};
  for (const [a, b, col] of [["V32_s100", "V32_s085", "#3b82f6"], ["D_merged_s100", "D_merged_s085", "#eab308"], ["C2_A3_s100", "C2_A3_s085", "#f43f5e"], ["V35_Final_s100", "V35_Final_s085", "#10b981"], ["V35_Seed2_s100", "V35_Seed2_s085", "#059669"]]) {{
    const p0 = DATA.holdout.find(x => x.label === a), p1 = DATA.holdout.find(x => x.label === b);
    if (p0 && p1) {{
      for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
        svg.appendChild(el("line", {{x1: sp.sx(p0.dc), y1: sp.sy(p0[yK]), x2: sp.sx(p1.dc), y2: sp.sy(p1[yK]), stroke: col, "stroke-width": 2.4}}));
      }}
    }}
  }}
  for (const p of DATA.holdout) {{
    const col = cols[p.label] || "#f43f5e";
    for (const [sp, yK] of [[spL, "ds"], [spR, "t1"]]) {{
      const cx = sp.sx(p.dc), cy = sp.sy(p[yK]);
      const c = el("circle", {{cx, cy, r: p.label.startsWith("V35_") ? 6.0 : 5.0, fill: col, stroke: "#fff", "stroke-width": 1}});
      c.onmouseenter = () => {{ info.textContent = `[Holdout-750] ${{p.label}} | C=${{p.dc.toFixed(4)}} S=${{p.ds.toFixed(4)}} Top1=${{p.t1.toFixed(2)}}% LP=${{p.lpips}} Same=${{p.same}}%`; }};
      svg.appendChild(c);
      const dy = p.label === "V35_Seed2_s085" ? 12 : -5;
      svg.appendChild(el("text", {{x: cx + 7, y: cy + dy, class: "pt-lbl", style: `fill:${{col}};font-weight:700`}}, p.label));
    }}
  }}
}}

function renderRtx3060() {{
  svg.setAttribute("viewBox", "0 0 960 300");
  const r = DATA.rtx3060 || {{}};
  const sp = r.speeds || {{}};
  legendEl.innerHTML = `
    <span class="lg-item"><span class="swatch" style="background:#059669"></span><b>V35 4090 Baseline</b></span>
    <span class="lg-item"><span class="swatch" style="background:#64748b;border-top:1.5px dashed #94a3b8"></span>3060 Reference (P B4=${{sp.ref_p_b4||3.10}} / E B4=${{sp.ref_e_b4||6.92}} img/s)</span>
    <span class="lg-item"><span class="swatch" style="background:#3b82f6"></span><b>3060 Optimized PyTorch (P B4=${{sp.opt_p_b4||5.49}} / E B2=${{sp.opt_e_b2||12.31}} img/s)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#ec4899"></span><b>3060 Fast-5 Euler (P B4=${{sp.fast5_p_b4||6.51}} img/s, 20 NFE)</b></span>
    <span class="lg-item"><span class="swatch" style="background:#0284c7"></span>External Lightweight</span>
  `;
  const spA = drawPanel(44, 22, 264, 242, {{x0: 0.28, x1: 0.90, y0: 0.36, y1: 0.618, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0.40, 0.45, 0.50, 0.55, 0.60], title: "(a) 3060 Test750 非劣: DINO-C vs DINO-S", xLabel: "DINO-C ↑", yLabel: "DINO-S ↑"}});
  const spB = drawPanel(368, 22, 264, 242, {{x0: 0.28, x1: 0.90, y0: 0.0, y1: 99.0, xTicks: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], yTicks: [0, 20, 40, 60, 80], yFmt: v => v + "%", title: "(b) 3060 Test750 非劣: DINO-C vs Top-1", xLabel: "DINO-C ↑", yLabel: "CSD Top-1 (%) ↑"}});
  const spC = drawPanel(690, 22, 256, 242, {{x0: 0.10, x1: 22.0, y0: 0.0, y1: 99.0, logX: true, xTicks: [0.2, 1, 5, 10, 20], xFmt: v => v < 1 ? v.toFixed(1) : v.toFixed(0), yTicks: [0, 20, 40, 60, 80], yFmt: v => v + "%", title: "(c) 3060 Host E2E 吞吐 vs CSD Top-1", xLabel: "RTX 3060 Host E2E (img/s, log) ↑", yLabel: "CSD Top-1 (%) ↑", shade: [5.0, 22.0, "#3b82f6"]}});

  for (const [panel, yK, isSpd] of [[spA, "ds", false], [spB, "t1", false], [spC, "t1", true]]) {{
    const xK = isSpd ? "ips" : "dc";
    for (const b of (DATA.external || []).filter(x => x[xK] >= (isSpd ? 0.1 : 0.28))) {{
      const cx = panel.sx(b[xK]), cy = panel.sy(b[yK]);
      const mk = el("rect", {{x: cx - 3.3, y: cy - 3.3, width: 6.6, height: 6.6, fill: "#0284c7", opacity: 0.72, stroke: "#ffffff", "stroke-width": 0.6}});
      mk.onmouseenter = () => {{ info.textContent = `[External] ${{b.name}} | C=${{b.dc.toFixed(4)}} S=${{b.ds.toFixed(4)}} Top1=${{b.t1.toFixed(2)}}% Speed=${{b.ips}} img/s`; }};
      svg.appendChild(mk);
      if (isSpd && ["StyleShot", "StyleID", "StyTr2", "AesPA-Net", "Hist2Style"].includes(b.short)) {{
        svg.appendChild(el("text", {{x: cx + 5, y: cy + 3, "text-anchor": "start", class: "pt-lbl"}}, b.short));
      }}
    }}
    if (!isSpd) {{
      const v35 = (DATA.ours_pcore || []);
      svg.appendChild(el("path", {{d: v35.map((d, i) => `${{i ? "L" : "M"}}${{panel.sx(d.dc).toFixed(1)}},${{panel.sy(d[yK]).toFixed(1)}}`).join(" "), fill: "none", stroke: "#059669", "stroke-width": 2.0, opacity: 0.55}}));
    }}
    const groups = [
      ["3060 Reference", (r.ref_p || []).concat(r.ref_e || []), "#94a3b8", "4,3", 4.6],
      ["3060 Optimized", (r.opt_p || []).concat(r.opt_e || []), "#3b82f6", "", 4.2],
      ["3060 Fast-5", (r.fast5_p || []), "#ec4899", "2,2", 3.8],
    ];
    for (const name of ["trt", "encoder", "cfg", "combined"]) {{
      const pts = (DATA.distillation || []).filter(p => p.profile === name && (!isSpd || p.ips));
      if (pts.length) groups.push(["3060 " + name, pts, "#a855f7", "3,2", 4]);
    }}
    for (const [label, pts, col, dash, rad] of groups) {{
      const pPts = pts.filter(x => x.knob.startsWith("s"));
      const ePts = pts.filter(x => x.knob.startsWith("l"));
      for (const seg of [pPts, ePts]) {{
        if (!seg.length) continue;
        if (!isSpd) {{
          svg.appendChild(el("path", {{d: seg.map((d, i) => `${{i ? "L" : "M"}}${{panel.sx(d.dc).toFixed(1)}},${{panel.sy(d[yK]).toFixed(1)}}`).join(" "), fill: "none", stroke: col, "stroke-width": label.includes("Optimized") ? 2.4 : 1.7, ...(dash ? {{"stroke-dasharray": dash}} : {{}})}}));
        }} else {{
          svg.appendChild(el("line", {{x1: panel.sx(seg[0].ips), y1: panel.sy(Math.min(...seg.map(x => x.t1))), x2: panel.sx(seg[0].ips), y2: panel.sy(Math.max(...seg.map(x => x.t1))), stroke: col, "stroke-width": label.includes("Optimized") ? 2.6 : 1.8, ...(dash ? {{"stroke-dasharray": dash}} : {{}})}}));
        }}
        for (const d of seg) {{
          const cx = panel.sx(d[xK]), cy = panel.sy(d[yK]);
          const pt = el("circle", {{cx, cy, r: rad, fill: label.includes("Reference") ? "none" : col, stroke: label.includes("Reference") ? col : "#ffffff", "stroke-width": label.includes("Reference") ? 1.8 : 0.8}});
          pt.onmouseenter = () => {{ info.textContent = `[${{label}} · ${{d.hw}}] ${{d.knob}} | C=${{d.dc.toFixed(4)}} S=${{d.ds.toFixed(4)}} Top1=${{d.t1.toFixed(2)}}% LP=${{d.lpips}} Same=${{d.same}}% Speed=${{d.ips}} img/s`; }};
          svg.appendChild(pt);
        }}
      }}
    }}
    if (isSpd && (r.ref_p || []).length && (r.opt_p || []).length) {{
      const rp = r.ref_p.find(x => x.knob === "s100"), op = r.opt_p.find(x => x.knob === "s100"), fp = (r.fast5_p || []).find(x => x.knob === "s100");
      if (rp && op) {{
        svg.appendChild(el("line", {{x1: panel.sx(rp.ips), y1: panel.sy(rp.t1), x2: panel.sx(op.ips), y2: panel.sy(op.t1), stroke: "#3b82f6", "stroke-width": 1.3, "stroke-dasharray": "3,2"}}));
        svg.appendChild(el("text", {{x: panel.sx(op.ips) - 4, y: panel.sy(op.t1) - 10, "text-anchor": "end", class: "pt-lbl", style: "fill:#60a5fa"}}, `P Opt ${{op.ips.toFixed(2)}} (1.77x)`));
      }}
      if (fp) {{
        svg.appendChild(el("text", {{x: panel.sx(fp.ips) + 5, y: panel.sy(fp.t1) + 12, "text-anchor": "start", class: "pt-lbl", style: "fill:#f472b6"}}, `Fast-5 ${{fp.ips.toFixed(2)}}`));
      }}
      const re = (r.ref_e || []).find(x => x.knob === "l050"), oe = (r.opt_e || []).find(x => x.knob === "l050");
      if (re && oe) {{
        svg.appendChild(el("line", {{x1: panel.sx(re.ips), y1: panel.sy(re.t1), x2: panel.sx(oe.ips), y2: panel.sy(oe.t1), stroke: "#06b6d4", "stroke-width": 1.3, "stroke-dasharray": "3,2"}}));
        svg.appendChild(el("text", {{x: panel.sx(oe.ips) - 3, y: panel.sy(oe.t1) + 14, "text-anchor": "end", class: "pt-lbl", style: "fill:#22d3ee"}}, `E Opt ${{oe.ips.toFixed(2)}} (1.86x)`));
      }}
    }}
  }}
}}

function draw() {{
  svg.innerHTML = "";
  if (curView === "triptych") renderTriptych();
  else if (curView === "rtx3060") renderRtx3060();
  else if (curView === "v36_one") renderV36One();
  else if (curView === "v36_training") renderV36Training();
  else if (curView === "v35_final") renderV35Final();
  else if (curView === "ablations") renderAblations();
  else renderHoldout();
}}

document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => {{
  document.querySelectorAll("[data-view]").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  curView = b.dataset.view;
  draw();
}});
draw();
</script>
</body>
</html>"""


def main() -> None:
    if "--stage1-results" in sys.argv:
        from exp.stage1_recipe.evaluation.final import render
        position = sys.argv.index("--stage1-results")
        if position + 1 >= len(sys.argv):
            raise ValueError("--stage1-results requires a verified pareto_points.json")
        render(Path(sys.argv[position + 1]))
        return
    if "--compare-aggregation" in sys.argv:
        from docs.performance.protocol_comparison.plot import main as compare_aggregation
        compare_aggregation()
        return
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = collect_triptych_data()
    save_matplotlib_triptych(data)
    save_ecore_training_curve(data)
    (FIG_DIR / "cleave_pareto_latest.html").write_text(build_interactive_html(data), encoding="utf-8")
    from docs.performance.plot_v37_extension import append_v37_views
    append_v37_views(REPO, FIG_DIR, _collect_v36_reports()["i2"])
    print(f"Wrote 1x3 Triptych HTML+SVG+PNG ({len(data['ours_pcore'])} P-Core pts, {len(data['ours_ecore'])} E-Core pts, {len(data['holdout'])} holdout pts)")


if __name__ == "__main__":
    from docs.performance.plot_f1_extension import cli
    cli(main, REPO, FIG_DIR)
