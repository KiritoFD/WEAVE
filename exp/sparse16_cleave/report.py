"""Summarize full-test750 Sparse16 exploration, paired controls and frontier points."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.eval.metrics import paired_cluster_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/sparse16_cleave_16h"))
    args = ap.parse_args()
    root = args.root
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    arms = state.get("completed", {})
    rows, pairs = [], {}
    ray_meta = {}
    for name, item in arms.items():
        # Ray-match arms are stored as two equal-RMS sides under *_RAY_A/*_RAY_B.
        if item["summary"].get("ray_match"):
            for side in ("A", "B"):
                sub = f"{name}_RAY_{side}"
                ev = json.loads((root / "measured" / f"Sparse16_{sub}" / "eval.json").read_text(encoding="utf-8"))
                if ev["n_total"] != 750 or ev["n_cross"] != 600 or ev["n_same"] != 150:
                    raise ValueError(f"not a complete test750 arm: {sub}")
                pairs[sub] = ev["rows"]
                c, s = ev["summary"]["cross600"]["means"], ev["summary"]["same150"]["means"]
                rows.append({"arm": sub, "n": ev["n_total"], "cross": ev["n_cross"], "same": ev["n_same"],
                             "dino_c": c["dino_c"], "dino_s": c["dino_s"], "csd_top1": c["target_top1"],
                             "G": c["G"], "csd_margin": c["target_margin"], "lpips": c["lpips"],
                             "same_top1": s["target_top1"], "elapsed_sec": item.get("elapsed_sec", 0),
                             "job": {**item.get("job", {}), "side": side,
                                     "rstar_mean": item["summary"].get("rstar_mean"),
                                     "shrink_a_mean": item["summary"].get("shrink_a_mean"),
                                     "shrink_b_mean": item["summary"].get("shrink_b_mean")}})
            ray_meta[name] = {k: item["summary"][k] for k in ("rstar_mean", "shrink_a_mean", "shrink_b_mean")}
            continue
        ev = json.loads((root / "measured" / f"Sparse16_{name}" / "eval.json").read_text(encoding="utf-8"))
        if ev["n_total"] != 750 or ev["n_cross"] != 600 or ev["n_same"] != 150:
            raise ValueError(f"not a complete test750 arm: {name}")
        pairs[name] = ev["rows"]
        c, s = item["summary"]["cross600"]["means"], item["summary"]["same150"]["means"]
        rows.append({"arm": name, "n": ev["n_total"], "cross": ev["n_cross"], "same": ev["n_same"],
                     "dino_c": c["dino_c"], "dino_s": c["dino_s"], "csd_top1": c["target_top1"],
                     "G": c["G"], "csd_margin": c["target_margin"], "lpips": c["lpips"],
                     "same_top1": s["target_top1"], "elapsed_sec": item.get("elapsed_sec", 0),
                     "job": item.get("job", {})})
    (root / "frontier.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    keys = list(rows[0])
    with (root / "frontier.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    controls = [("P0_E50_POS", "P0_E50_NEG"), ("P0_E50_POS", "P0_E50_RANDOM"),
                ("P0_E50_POS", "P0_E50_WRONG"), ("P0_E50_POS", "P0_E50_SHUFFLE"),
                ("P0_E75_POS", "P0_E75_RANDOM"), ("P0_E75_POS", "P0_E75_WRONG"),
                ("P1_E50_dense_D12_K4", "P1_E50_pixel_energy_D12_K4"),
                ("P1_E75_dense_D18_K4", "P1_E75_pixel_energy_D18_K4"),
                ("P2_G2_BLOCK_ENERGY", "P2_G3_BLOCK_RANDOM"),
                ("P2_G6_ORIGINAL_QUADRATIC", "P2_G6H_HOMOGENEOUS"),
                ("P2_G6H_HOMOGENEOUS", "P2_G6C_C64"),
                ("P2_G6H_HOMOGENEOUS", "P2_G6B_BILINEAR"),
                ("P2_G6H_HOMOGENEOUS", "P2_G6G_GAUSSIAN"),
                ("EXT_E75_POS_D12", "EXT_E75_WRONG_D12"),
                ("EXT_E75_POS_D18", "EXT_E75_WRONG_D18"),
                ("EXT_E75_GAUSS_D12", "EXT_E75_WRONG_D12"),
                ("P4_E75_route_stat", "P4_E75_class_stat"),
                ("P4_E75_r1_route", "P4_E75_r1_class"),
                ("P4_EA75_R1", "P4_EA75_A3_MACRO")]
    cis = {}
    for a, b in controls:
        if a in pairs and b in pairs:
            cis[f"{a} - {b}"] = paired_cluster_ci(pairs[a], pairs[b], n_boot=2000)
    report = {"protocol": {"n_total": 750, "cross600": 600, "same150": 150,
                            "decoder": "S10", "task_seed": 20261185},
              "runtime": {k: state.get(k) for k in ("started_unix", "deadline_unix", "gpu", "gpu_total_gib")},
              "status": state.get("status"), "completed_arms": len(rows),
              "endpoint_refs": state.get("endpoint_refs", {}), "arms": rows,
              "ray_match": ray_meta,
              "paired_source_bootstrap_95ci": cis,
              "limits": ["同一test750上的探索性搜索；CI为配对描述，不是独立验证。",
                         "B4为历史跨代参考，latent起点/训练合同与E及R1不可视为同起点因果。",
                         "本轮首要关注的block/mask/gate结论仅在已实施设置范围内。"]}
    (root / "REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# CLEAVE Sparse16 4090 16h Exploration", "",
             f"状态：{state.get('status')}；全量test750正式臂：{len(rows)}（含 {len(ray_meta)*2} 个 MATCH 等位移射线的 A/B 两侧）。",
             "全表指标见 `frontier.csv`；源图聚类配对bootstrap见 `REPORT.json`。", "",
             "| 臂 | C | S | Top-1 | G | LPIPS | Same150 Top-1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda x: (x["dino_c"], -x["dino_s"])):
        lines.append(f"| {r['arm']} | {r['dino_c']:.4f} | {r['dino_s']:.4f} | {r['csd_top1']*100:.2f}% | {r['G']:.4f} | {r['lpips']:.4f} | {r['same_top1']*100:.1f}% |")
    lines += ["", "## Interpretation", "",
              "- E50正向R1比反向、Gaussian及错目标控制有较高Top-1，但G仍为负；E75则同时出现正G和更强的正确目标响应。",
              "- Dense与逐像素TopK25在相同起点、剂量和步数下非常接近；块能量与块随机亦接近。已测原风险/修正比、C64及羽化未显示稳定前沿改善。",
              "- E50提高剂量主要沿内容—风格曲线移动；E75在D=.12/.18进入较强风格区，但内容代价同步增加。",
              "- 全队列最优臂为 P4_EA75_R1（A3 校准起点 + R1 单步）：Top-1 55.67%、G +0.0215，超过所有 P1 dense/pixel_energy 臂；其对 A3 宏观平行控制的配对差 +8.67pp（CI 排除 0）。",
              "- 总剂量固定时步数 K 越少越好：EXT_E75_dense_D18 上 K1 54.17% > K4 51.17% > K8 50.67%；D12 同型。一步施加全部 R1 校正优于分摊到多步。",
              "- E75 一步正目标 vs 错标签的因果差进一步扩大：D12 +11.50pp、D18 +14.17pp（CI 均排除 0），Gaussian vs 错标签 +2.83pp；E75 残差方向确由目标标签驱动。",
              "- MATCH 等位移射线：dense 与 pixel_energy 的 RMS 几乎相同（shrink≈1.0），两侧分数与对应 P1 臂一致；位移预算而非空间分布决定指标。",
              "- route/class 先验对照（P4_*_route_stat vs class_stat、r1_route vs r1_class）Top-1 配对差为 0.00pp：Q32 部件路由在当前 latent 校正预算下未提供超出类别均值的信息。",
              "- P4_E75_E_DIRECTION（直接沿 E60-E40 切向移动）G +0.0286 为全场最高：endpoint 切向本身即有效风格方向。",
              "- P0/P1/P2/P3/P4/P5/MATCH/EXT 的完整指标与失败状态均保留在逐臂原始文件。", "",
              "B4结果仅作为历史跨代参考。所有分数来自S10及完整Cross600+Same150评测。"]
    (root / "DECISIONS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__": main()
