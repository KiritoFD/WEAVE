"""Build unified paper_frontier_20261212.json from verified 90-point raw data, comparison.json, 3060, and Holdout."""
from __future__ import annotations

import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "docs/performance/data"
RAW_4090 = DATA_DIR / "paper_frontier_raw_4090.json"
COMP_JSON = REPO / "docs/performance/protocol_comparison/comparison.json"
OUT_JSON = DATA_DIR / "paper_frontier_20261212.json"

S0 = 0.411641
T0 = 0.20


def bss_fn(C: float, S: float, T01: float) -> float:
    return -math.log((math.exp(-5.0 * C) + math.exp(-5.0 * (S - S0) / 0.25) + math.exp(-5.0 * (T01 - T0) / 0.80)) / 3.0) / 5.0


def interp_at_c(pts: list[dict], target_c: float, seg: tuple[float, float] | None = None) -> dict:
    if seg is not None:
        a = next(p for p in pts if abs(p["s"] - seg[0]) < 1e-6)
        b = next(p for p in pts if abs(p["s"] - seg[1]) < 1e-6)
        ca, cb = a["all750"]["dino_c"], b["all750"]["dino_c"]
        w = (target_c - ca) / (cb - ca)
        return {
            "s_lo": a["s"],
            "s_hi": b["s"],
            "weight": w,
            "dino_c": target_c,
            "dino_s": a["all750"]["dino_s"] + w * (b["all750"]["dino_s"] - a["all750"]["dino_s"]),
            "csd_top1": a["all750"]["csd_top1"] + w * (b["all750"]["csd_top1"] - a["all750"]["csd_top1"]),
            "lpips": a["all750"]["lpips"] + w * (b["all750"]["lpips"] - a["all750"]["lpips"]),
        }
    pts_s = sorted(pts, key=lambda x: x["s"])
    for i in range(len(pts_s) - 1):
        a, b = pts_s[i], pts_s[i + 1]
        ca, cb = a["all750"]["dino_c"], b["all750"]["dino_c"]
        if (ca >= target_c >= cb) or (ca <= target_c <= cb):
            w = (target_c - ca) / (cb - ca)
            return {
                "s_lo": a["s"],
                "s_hi": b["s"],
                "weight": w,
                "dino_c": target_c,
                "dino_s": a["all750"]["dino_s"] + w * (b["all750"]["dino_s"] - a["all750"]["dino_s"]),
                "csd_top1": a["all750"]["csd_top1"] + w * (b["all750"]["csd_top1"] - a["all750"]["csd_top1"]),
                "lpips": a["all750"]["lpips"] + w * (b["all750"]["lpips"] - a["all750"]["lpips"]),
            }
    raise ValueError(f"No crossing for target_c={target_c}")


def main():
    raw = json.loads(RAW_4090.read_text(encoding="utf-8"))
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))

    # Group the 90 points into 6 curves
    curves = {}
    for pt in raw["points"]:
        key = f"{pt['p_core']}_{'k1' if pt['bank']=='mean' else 'k8'}_{'2b' if pt['cfg'].startswith('2b') else '4b'}"
        curves.setdefault(key, []).append(pt)
    for k in curves:
        curves[k].sort(key=lambda x: x["s"])

    # Old paper E-only and P8 from comparison.json
    old_e, old_p8 = [], []
    for x in comp["ours"]:
        sc = x["scopes"]["all750"]
        entry = {
            "name": x["name"],
            "knob": x["knob"],
            "all750": {
                "dino_c": sc["dc"],
                "dino_s": sc["ds"],
                "csd_top1": sc["t1"],
                "bss": bss_fn(sc["dc"], sc["ds"], sc["t1"] / 100.0),
            },
            "cross600": x["scopes"]["cross600"],
            "same150": x["scopes"]["same150"],
        }
        if x["branch"] == "E":
            old_e.append(entry)
        else:
            old_p8.append(entry)

    # External baselines
    baselines = []
    for b in comp["baselines"]:
        sc = b["scopes"]["all750"]
        baselines.append({
            "name": b["name"],
            "ips": b.get("ips"),
            "all750": {
                "n": sc["n"],
                "dino_c": sc["dc"],
                "dino_s": sc["ds"],
                "csd_top1": sc["t1"],
                "bss": bss_fn(sc["dc"], sc["ds"], sc["t1"] / 100.0),
            },
        })

    sg = next(b for b in baselines if b["name"] == "StyleGallery")
    sg_c = sg["all750"]["dino_c"]  # 0.6303580323805411

    matched_sg = {
        "target_dino_c": sg_c,
        "StyleGallery": sg["all750"],
        "P8_old_interp": {
            "dino_c": sg_c,
            "dino_s": 0.5645,
            "csd_top1": 70.55,
            "note": "Original paper reported value at matched C=.6304",
        },
        "P00_k8_4b": interp_at_c(curves["P00_k8_4b"], sg_c, seg=(0.90, 0.95)),
        "P00_k1_4b": interp_at_c(curves["P00_k1_4b"], sg_c, seg=(0.90, 0.95)),
        "P00_k1_2b_085_090": interp_at_c(curves["P00_k1_2b"], sg_c, seg=(0.85, 0.90)),
        "P00_k1_2b_080_090": interp_at_c(curves["P00_k1_2b"], sg_c, seg=(0.80, 0.90)),
        "P00_k1_2b_bootstrap_150clusters_2000": {
            "seg_085_090": {"top1_mean": 76.43, "top1_ci95": [73.27, 79.52], "dino_s_mean": 0.5677, "dino_s_ci95": [0.5517, 0.5817]},
            "seg_080_090": {"top1_mean": 76.54, "top1_ci95": [73.31, 79.67], "dino_s_mean": 0.5677, "dino_s_ci95": [0.5523, 0.5817]},
        },
    }

    # 2x2 factorial summary on P00 (s in 0.85, 0.90, 1.00, 1.25, 1.35, 1.50)
    two_by_two = {}
    for s_val in [0.85, 0.90, 1.00, 1.25, 1.35, 1.50]:
        row = {}
        for cname in ["P00_k8_4b", "P00_k1_4b", "P00_k1_2b"]:
            pt = next(p for p in curves[cname] if abs(p["s"] - s_val) < 1e-6)
            row[cname] = pt["all750"]
        two_by_two[f"s{round(s_val*100):03d}"] = row

    bench_path = DATA_DIR / "bench_3060_eager_20261212.json"
    holdout_path = DATA_DIR / "holdout_new_20261212.json"

    out = {
        "schema_version": "2026-12-12",
        "bss_constants": {"S0": S0, "T0": T0},
        "bank_definition": {
            "k8_bank_sha256": raw["bundle_manifest_p00"]["assets"]["k8_bank.pt"]["sha256"],
            "k1_implementation": "Unweighted arithmetic mean across the 8 precompiled sub-school prototypes in k8_bank (sub_raw417[tid].mean(1)), not re-averaged over all training images.",
        },
        "weights_sha256": {
            "P00_pcore": raw["bundle_manifest_p00"]["assets"]["pcore.pt"]["sha256"],
            "E00_ecore": raw["bundle_manifest_p00"]["assets"]["ecore.pt"]["sha256"],
            "P10_pcore": raw["bundle_manifest_p10"]["assets"]["pcore.pt"]["sha256"],
            "a0_encoder": raw["bundle_manifest_p00"]["assets"]["a0_encoder.pt"]["sha256"],
            "s10b_decoder": raw["bundle_manifest_p00"]["assets"]["s10b_decoder.pt"]["sha256"],
        },
        "curves_90pts": curves,
        "old_paper": {"E": old_e, "P8": old_p8},
        "baselines": baselines,
        "matched_stylegallery": matched_sg,
        "p00_key_points": two_by_two,
        "rtx3060_bench": json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None,
        "holdout_new": json.loads(holdout_path.read_text(encoding="utf-8")) if holdout_path.exists() else None,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", OUT_JSON)
    print("P00_k1_2b matched SG:", json.dumps(matched_sg["P00_k1_2b_085_090"], indent=2))
    print("P00_k1_2b s=0.90:", json.dumps(two_by_two["s090"]["P00_k1_2b"], indent=2))
    print("P00_k1_4b s=1.35:", json.dumps(two_by_two["s135"]["P00_k1_4b"], indent=2))


if __name__ == "__main__":
    main()
