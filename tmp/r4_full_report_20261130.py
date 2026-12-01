import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
RUN = ROOT / "runs/r4_recipe_tuning_20261130"
BUNDLE = RUN / "source_evidence/r4_1_evidence"
OUT = ROOT / "docs/performance/protocol_comparison/r4_recipe_tuning_20261130"
FIGURES = OUT / "figures"
REPORT = OUT / "R4_RECIPE_TUNING_20261130.md"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)

manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
continuation = json.loads((RUN / "r4_1_remote_summary.json").read_text(encoding="utf-8-sig"))
pilot = json.loads((BUNDLE / "reports/pilot_REPORT.json").read_text(encoding="utf-8-sig"))
canonical_rows = json.loads((ROOT / "eval_protocol/tasks_750.json").read_text(encoding="utf-8"))["tasks"]
canonical = {row["task_id"]: row for row in canonical_rows}
if len(canonical) != 750:
    raise ValueError("canonical protocol must contain 750 unique tasks")
source_ids = list(dict.fromkeys(row["source_stem"] for row in canonical_rows))
source_index = {name: index for index, name in enumerate(source_ids)}
draws_cross = np.random.default_rng(20261129).integers(0, 150, size=(2000, 150))
draws_same = np.random.default_rng(20261130).integers(0, 150, size=(2000, 150))
metrics = ("dino_c", "dino_s", "target_top1", "lpips")
metric_aliases = {"target_top1": ("target_top1", "top1")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_eval(record):
    path = BUNDLE / record["bundle_path"]
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != record["sha256"]:
        raise ValueError(f"evidence hash mismatch: {path}")
    payload = json.loads(blob)
    if (payload.get("n_total"), payload.get("n_cross"), payload.get("n_same")) != (750, 600, 150):
        raise ValueError(f"bad protocol counts: {path}")
    rows = payload.get("rows", [])
    if len(rows) != 750 or {row.get("task_id") for row in rows} != set(canonical):
        raise ValueError(f"noncanonical task identity set: {path}")
    out = {}
    for row in rows:
        task = canonical[row["task_id"]]
        if (row.get("is_cross") != task["is_cross"] or
                row.get("src_stem") != task["source_stem"] or
                row.get("tgt_style") != task["target_style"]):
            raise ValueError(f"task metadata mismatch: {path} {row['task_id']}")
        for key in metrics:
            candidates = metric_aliases.get(key, (key,))
            if not any(candidate in row for candidate in candidates):
                raise ValueError(f"missing {key}: {path}")
        if "target_top1" not in row and "top1" in row:
            row["target_top1"] = row["top1"]
        out[row["task_id"]] = row
    return out


def mean(rows, key, cross):
    selected = [row for row in rows.values() if bool(row["is_cross"]) == cross]
    return float(np.mean([row[key] for row in selected]))


def paired_ci(candidate, baseline, scope, key):
    tasks = [task for task in candidate if bool(candidate[task]["is_cross"]) == scope]
    if set(candidate) != set(baseline):
        raise ValueError("paired comparison task identities differ")
    grouped = np.zeros(150, dtype=np.float64)
    cluster_counts = np.zeros(150, dtype=np.int64)
    for task in tasks:
        idx = source_index[candidate[task]["src_stem"]]
        grouped[idx] += float(candidate[task][key]) - float(baseline[task][key])
        cluster_counts[idx] += 1
    draws = draws_cross if scope else draws_same
    sample = grouped[draws].sum(axis=1) / cluster_counts[draws].sum(axis=1)
    vals = np.array([float(candidate[t][key]) - float(baseline[t][key]) for t in tasks])
    return {"mean": float(vals.mean()), "ci95": [float(x) for x in np.percentile(sample, [2.5, 97.5])],
            "n": len(tasks), "clusters": 150}


records = []
evaluations = {}
for record in manifest["evaluations"]:
    rows = load_eval(record)
    bundle_path = record["bundle_path"].split("/")
    family, label = bundle_path[1], bundle_path[2]
    level = bundle_path[3]
    if family == "continuation_weights":
        source_arm, weight = label.split("__", 1)[1].rsplit("__", 1)
        display_arm = f"{source_arm} [{weight}]"
        core = "P" if source_arm.startswith("R4-P") else "E"
        level = bundle_path[3]
    else:
        display_arm, weight = label, None
        core = "P" if label.startswith("R0-P") or label.startswith("R1-") or label.startswith("R2-") or label.startswith("R4-P") else (
            "E" if label.startswith(("R0-E", "R3-E", "R5-E")) else "system")
    key = (family, label, level)
    if key in evaluations:
        raise ValueError(f"duplicate evidence key {key}")
    evaluations[key] = rows
    cross = {metric: mean(rows, metric, True) for metric in metrics}
    same = {metric: mean(rows, metric, False) for metric in metrics}
    records.append({"family": family, "label": label, "arm": display_arm, "core": core,
                    "level": level, "weight_source": weight,
                    "evaluation_file": record["bundle_path"], "sha256": record["sha256"],
                    "n_total": 750, "n_cross": 600, "n_same": 150,
                    "cross600": cross, "same150": same})

if len(records) != 339 or manifest["evaluation_count"] != 339:
    raise ValueError(f"expected all 339 source evaluations, got {len(records)}")
if len({record["sha256"] for record in records}) < 250:
    raise ValueError("unexpectedly few unique task-evaluation files")


def get_rows(family, arm, level):
    candidates = [(key, value) for key, value in evaluations.items()
                  if key[0] == family and key[1] == arm and key[2] == level]
    if len(candidates) != 1:
        raise KeyError((family, arm, level, len(candidates)))
    return candidates[0][1]


def family_arm(core, name):
    if name.startswith("R6-joint-"):
        return "continuation", name
    if name.startswith("R6-") or name.startswith("R4-") or name.startswith("R5-") or name.startswith("R3-") or name.startswith("R2-"):
        return "continuation", name
    return "pilot", name


# Exact-knob comparisons against the old frozen weights.
exact_baselines = {"P": {"s060": "R0-P-original", "s085": "R0-P-original", "s125": "R0-P-original"},
                   "E": {"l050": "R0-E-original", "l060": "R0-E-original", "l075": "R0-E-original"}}
exact = []
for record in records:
    core, level = record["core"], record["level"]
    if core not in exact_baselines or level not in exact_baselines[core] or record["arm"].startswith("R0-"):
        continue
    baseline_name = exact_baselines[core][level]
    base = get_rows("pilot", baseline_name, level)
    candidate = evaluations[(record["family"], record["label"], level)]
    exact.append({"arm": record["arm"], "level": level, "family": record["family"],
                  "cross600": {metric: paired_ci(candidate, base, True, metric) for metric in metrics},
                  "same150": {metric: paired_ci(candidate, base, False, metric) for metric in metrics}})
exact_display = {}
for item in exact:
    key = (item["arm"], item["level"])
    current = exact_display.get(key)
    if current is None or item["family"] == "continuation":
        exact_display[key] = item


def interpolate_rows(points, target):
    values = []
    for level, rows in points.items():
        values.append((mean(rows, "dino_c", True), level, rows))
    values.sort(key=lambda row: row[0])
    for content, level, rows in values:
        if abs(content - target) < 1e-9:
            return rows, {"levels": [level], "weights": [1.0]}
    for (ca, la, a), (cb, lb, b) in zip(values, values[1:]):
        if ca <= target <= cb and cb - ca > 1e-9:
            weight = (target - ca) / (cb - ca)
            mixed = {}
            for task in a:
                if a[task]["src_stem"] != b[task]["src_stem"] or a[task]["is_cross"] != b[task]["is_cross"]:
                    raise ValueError("task metadata changed across strengths")
                mixed[task] = dict(a[task])
                for metric in metrics:
                    mixed[task][metric] = (1 - weight) * float(a[task][metric]) + weight * float(b[task][metric])
            return mixed, {"levels": [la, lb], "weights": [1 - weight, weight]}
    return None, None


matched = []
baseline_levels = {"P": {"s060": get_rows("pilot", "R0-P-original", "s060"),
                         "s085": get_rows("pilot", "R0-P-original", "s085"),
                         "s125": get_rows("pilot", "R0-P-original", "s125")},
                   "E": {"l050": get_rows("pilot", "R0-E-original", "l050"),
                         "l060": get_rows("pilot", "R0-E-original", "l060"),
                         "l075": get_rows("pilot", "R0-E-original", "l075")}}
targets = {"P": (0.72, 0.61), "E": (0.78, 0.72)}
baseline_c = {core: [mean(rows, "dino_c", True) for rows in levels.values()]
              for core, levels in baseline_levels.items()}
base_brackets = {"P": list(baseline_levels["P"]), "E": list(baseline_levels["E"])}
for core in ("P", "E"):
    eligible = [record for record in records if record["core"] == core and record["arm"].startswith(f"R{2 if core == 'P' else 3 if record['arm'].startswith('R3') else 5}-")]
    # Report all P/E experimental arms, not just the conditional-correction stages.
    eligible = [record for record in records if record["core"] == core and
                record["arm"].startswith(("R2-", "R3-", "R4-", "R5-")) and record["weight_source"] is None]
    names = sorted({record["arm"] for record in eligible})
    for name in names:
        arm_records = [r for r in eligible if r["arm"] == name]
        levels = {r["level"]: evaluations[(r["family"], r["label"], r["level"])] for r in arm_records}
        for target in targets[core]:
            base_rows, base_bracket = interpolate_rows(baseline_levels[core], target)
            cand_rows, cand_bracket = interpolate_rows(levels, target)
            if base_rows is None or cand_rows is None:
                continue
            matched.append({"core": core, "arm": name, "target_dino_c": target,
                            "baseline_bracket": base_bracket, "candidate_bracket": cand_bracket,
                            "cross600": {metric: paired_ci(cand_rows, base_rows, True, metric) for metric in metrics},
                            "same150": {metric: paired_ci(cand_rows, base_rows, False, metric) for metric in metrics}})

schedule_comparisons = {}
schedule_source = json.loads((RUN / "r1_schedule_comparisons.json").read_text(encoding="utf-8-sig"))
for key, summary in schedule_source.items():
    if not key.startswith("R1-schedule-") or key.startswith("R1-schedule-legacy/"):
        continue
    arm, level = key.split("/", 1)
    cand = get_rows("pilot", arm, level)
    base = get_rows("pilot", "R1-schedule-legacy", level)
    schedule_comparisons[key] = {
        "cross600": {metric: paired_ci(cand, base, True, metric) for metric in metrics},
        "same150": {metric: paired_ci(cand, base, False, metric) for metric in metrics},
        "source_report": summary,
    }

arm_index = {arm["name"]: arm for arm in continuation["arms"]}
train_rows = []
for arm in continuation["arms"]:
    result = arm.get("result") or {}
    if result.get("updates") is not None:
        recipe = result.get("recipe") or {}
        train_rows.append({"arm": arm["name"], "status": arm["status"], "stage": arm.get("stage"),
                           "updates": result.get("updates"), "train_min": result.get("train_min"),
                           "peak_vram_gb": result.get("peak_vram_gb"), "recipe": recipe,
                           "checkpoint": result.get("checkpoint"), "checkpoint_sha256": result.get("checkpoint_sha256"),
                           "levels": [point["level"] for point in result.get("levels", [])]})

data = {"created_at_local": "2026-11-30 Asia/Shanghai", "protocol": manifest["protocol"],
        "source_manifest_sha256": sha(RUN / "source_evidence/r4_1_evidence/manifest.json"),
        "source_records": records, "exact_strength_paired_comparisons": exact,
        "matched_content_paired_comparisons": matched,
        "schedule_same_strength_paired_comparisons": schedule_comparisons,
        "training_arms": train_rows,
        "pilot_status": pilot, "continuation_status": {"run_status": continuation["run_status"],
             "counts": continuation["counts"], "arm_count": continuation["arm_count"],
             "unresolved_arms": continuation["unresolved_arms"],
             "winners": continuation["winners"], "research_winners": continuation["research_winners"],
             "final_research_winners": continuation["final_research_winners"]}}
json_out = DATA / "complete_results_and_paired_statistics.json"
json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pct(value):
    return f"{100 * value:.2f}%"


def fmt_delta(value, metric):
    if metric == "target_top1":
        return f"{100 * value:+.2f} pp"
    return f"{value:+.4f}"


def interval(value, metric):
    return f"{fmt_delta(value['mean'], metric)} [{fmt_delta(value['ci95'][0], metric)}, {fmt_delta(value['ci95'][1], metric)}]"


lines = [
    "# CLEAVE R4.1 4090 配方调参完整结果报告",
    "",
    "**核查时间：2026-11-30（北京时间）。** 本报告汇总 4090 上的 R4.1 pilot 与 continuation；最终队列状态为 `COMPLETE_WITH_GAPS`。所有结论以逐任务 test750 JSON 重算。",
    "",
    "> **结论：有变体改善了原版的个别指标和局部工作点，但没有变体在完整质量前沿上证明全面超过原版。** 直接拼合续训的 E+P 在强风格 s=1.50，CSD Top-1 为 87.00%，原版组合为 91.00%；单独新 P 的 Top-1 也没有可靠提高。若只看 E 的高内容端，续训/目标变体可提高 DINO-C 或降低 LPIPS，但 DINO-S、Top-1 或工作点选择存在代价。当前不建议替换论文原版 checkpoint。",
    "",
    "## 1. 实验完成状态",
    "",
    f"- 4090 continuation 报告：`{continuation['run_status']}`，{continuation['arm_count']} 条队列条目：" + ", ".join(f"{key} {value}" for key, value in continuation["counts"].items()) + ".",
    "- Pilot 状态来自 `pilot_REPORT.json`， continuation 状态来自 `r4_1_remote_summary.json`。其中已完成臂有复用既有 pilot 的条目，不把 `REUSED` 重复当成新训练。",
    "- 本地归档的逐任务证据包含 **339 个 full test750 评测 JSON**，分布为 pilot 73、continuation 230、训练中间权重候选 36；共校验 254,250 行，所有文件 SHA-256、750 个 canonical task ID、Cross/Same 标签和分母均通过核对。",
    "- 训练权重比较、R6 四格系统评估和 R6 E 续训都纳入数据；四个 `R6-joint` 是评估 2×2 系统组合，不是 4 次额外训练。",
    "- 原版基准为冻结的 V34 C2 44M-Q32 P 和 V32 E-Core checkpoint。所有图像经 S10 解码，Same150 正常走模型，没有 bypass。Cross600/Same150 分开。",
    "- R1 schedule pilot 是旧四处原工作档位 `.105/.115/.130/.135` 下的推理旋钮控制；与原 legacy 同档逐任务行比较，不属于重新训练。",
    "",
    "## 2. 是否超过原版",
    "",
    "| 对比 | 原版 | 候选 | 观察 |",
    "|---|---:|---:|---|",
]

def raw_summary(family, arm, level):
    rows = get_rows(family, arm, level)
    return {"dino_c": mean(rows,"dino_c",True), "dino_s": mean(rows,"dino_s",True),
            "top1": mean(rows,"target_top1",True), "lpips": mean(rows,"lpips",True),
            "same_top1": mean(rows,"target_top1",False)}

base_joint = get_rows("continuation", "R6-joint-B00", "s150")
new_joint = get_rows("continuation", "R6-joint-B11", "s150")
base_joint_summary = {k: mean(base_joint, k, True) for k in metrics}
new_joint_summary = {k: mean(new_joint, k, True) for k in metrics}
joint_delta = {k: paired_ci(new_joint, base_joint, True, k) for k in metrics}
lines.append(f"| E/P 双核 s=1.50 | C {base_joint_summary['dino_c']:.4f}；S {base_joint_summary['dino_s']:.4f}；Top-1 {pct(base_joint_summary['target_top1'])}；LPIPS {base_joint_summary['lpips']:.4f} | C {new_joint_summary['dino_c']:.4f}；S {new_joint_summary['dino_s']:.4f}；Top-1 {pct(new_joint_summary['target_top1'])}；LPIPS {new_joint_summary['lpips']:.4f} | Top-1 {interval(joint_delta['target_top1'],'target_top1')}；C/S/LPIPS 有取舍 |")
for arm, level in [("R4-P-Mu-Std", "s085"), ("R5-E-G0", "l060"), ("R6-E-extend", "l075")]:
    core = "P" if arm.startswith("R4") else "E"
    base_arm = "R0-P-original" if core == "P" else "R0-E-original"
    base = raw_summary("pilot", base_arm, level)
    candidate_family = "continuation"
    cand = raw_summary(candidate_family, arm, level)
    lines.append(f"| {arm} / {level} | C {base['dino_c']:.4f}；S {base['dino_s']:.4f}；Top-1 {pct(base['top1'])}；LPIPS {base['lpips']:.4f} | C {cand['dino_c']:.4f}；S {cand['dino_s']:.4f}；Top-1 {pct(cand['top1'])}；LPIPS {cand['lpips']:.4f} | 见下文原始配对区间；局部增益不等于整体支配 |")

lines += [
    "",
    "### R1 推理旋钮同强度结果",
    "",
    "旧生产区间 `.105/.115/.130/.135` 内，用同一 P checkpoint 扫描 λ、τ₀ 和两者联动。以下 Δ 对照各档 legacy；它们不增加模型训练结果，也不能外推到 `.01` 密网格。",
    "",
    "| 旋钮 / 档位 | ΔC | ΔS | ΔTop-1 pp [95% CI] | ΔLPIPS |",
    "|---|---:|---:|---:|---:|",
]
for key, item in schedule_comparisons.items():
    cross = item["cross600"]
    lines.append(f"| {key} | {fmt_delta(cross['dino_c']['mean'],'dino_c')} | {fmt_delta(cross['dino_s']['mean'],'dino_s')} | {interval(cross['target_top1'],'target_top1')} | {fmt_delta(cross['lpips']['mean'],'lpips')} |")
lines += [
    "",
    "R6 的双核强度 s=1.50 是最直接的系统对比：换成续训 E 和研究候选 P 后 Top-1 下降 4.00 个百分点；DINO-C 上升约 .0243，DINO-S 下降约 .0090。差异显示内容/风格权衡移动了，不能把高内容一侧的改善写成总体超越。原版同强度的值来自 R6 同一批次评估，避免把不同评估任务顺序的汇总小数直接作配对检验。",
    "",
    "## 3. 原版逐点质量与同档配对统计",
    "",
    "下表是每个 R4/R5 训练变体在原版可直接比较档位上的 Cross600 均值差及以 150 张源图为 cluster 的 95% bootstrap CI。Top-1 差以百分点表示。DINO-C、DINO-S 越高越好；LPIPS 是源图相似度/变化量，不单独定义为质量越高越好。CI 只表达图像级不确定性，不含训练种子方差；本轮测试集曾用于矩阵筛选。",
    "",
    "| 变体 / 档位 | ΔDINO-C [95% CI] | ΔDINO-S [95% CI] | ΔTop-1 pp [95% CI] | ΔLPIPS [95% CI] |",
    "|---|---:|---:|---:|---:|",
]
for item in exact_display.values():
    if item["family"] == "continuation_weights":
        continue
    row = [item["arm"], item["level"]]
    delta = item["cross600"]
    lines.append(f"| {item['arm']} / {item['level']} | {interval(delta['dino_c'],'dino_c')} | {interval(delta['dino_s'],'dino_s')} | {interval(delta['target_top1'],'target_top1')} | {interval(delta['lpips'],'lpips')} |")

lines += [
    "",
    "显著性判读应以区间是否跨 0 为准，不能只比较四位小数。R4 的训练主要是从冻结 P 起点低步数续训；R5 则从冻结 E 起点训练新配方；P 与 E 同时有不同的训练/评估组合，不将非同档结果拼在一起判断。",
    "",
    "## 4. 固定内容保持下的比较",
    "",
    "为了检查变体是否只是沿内容—风格曲线移动，另按 Cross600 的原始逐任务 DINO-C 对相邻已测档位做行级线性插值，再在固定 C=.72/.61（P）和 C=.78/.72（E）比较。插值是分析位置，不是新生成输出；区间以同一 150 个 source cluster 配对 bootstrap 重算。所有 95% CI 均来自上述 339 份已校验原始行，没有使用 continuation 汇总 JSON 里的疑似不一致区间。",
    "",
    "| 核/目标 C | 候选 | 区间内 ΔDINO-S | 区间内 ΔTop-1 pp | ΔLPIPS | 解释 |",
    "|---|---|---:|---:|---:|---|",
]
for item in matched:
    cross, same = item["cross600"], item["same150"]
    gains = []
    for metric, title in (("dino_s", "S"), ("target_top1", "Top-1")):
        ci = cross[metric]["ci95"]
        if ci[0] > 0:
            gains.append(f"Cross {title} CI > 0")
    guards = []
    if cross["lpips"]["ci95"][0] > 0 or same["lpips"]["ci95"][0] > 0:
        guards.append("LPIPS上升")
    if same["dino_c"]["ci95"][1] < 0:
        guards.append("Same DINO-C下降")
    if same["target_top1"]["ci95"][1] < 0:
        guards.append("Same Top-1下降")
    if not gains:
        gains = ["无可靠 Cross S/Top-1 增益"]
    note = "; ".join(gains + guards)
    lines.append(f"| {item['core']} / C={item['target_dino_c']:.2f} | {item['arm']} | {interval(cross['dino_s'],'dino_s')} | {interval(cross['target_top1'],'target_top1')} | {interval(cross['lpips'],'lpips')} | {note} |")

lines += [
    "",
    "### 判读",
    "",
    "- 固定 C 后若只有 DINO-S 的图像级区间高于零，属于特定内容点上的可见风格相似度改善；还要检查 CSD Top-1、Same150 与 LPIPS 护栏。不能把多个同一 test750 筛出来的最好档位当作盲测结论。",
    "- P 端有清晰的局部信号：原 C=.72（Top-1）位置，旧 F0 的目标胜率提高约 0.59 pp 且 source-bootstrap 区间排除 0；R4-P-Mu-Std 在 C=.72/.61 把 DINO-S 提高约 .00150/.00102，区间排除 0。它们也没有同一内容点上可确证的 Top-1 提升或全面护栏支配；R4-P-Mu-Std C=.61 的 Top-1 CI 跨 0。",
    "- E 端的新权重在原对齐点显示出内容—风格权衡：如 R5-E-G0 的原始 λ=.60 同档，DINO-C +.0292、LPIPS −.0195，但 DINO-S −.0149、Top-1 −6.83pp；固定 C=.78 时 DINO-S 改善约 .00440，但 Top-1 改变区间跨 0 且 Same150 Top-1 有 −0.67pp 点估计。因此不能称为整体更优。",
    "- R5-E-Pair50 和 R6-E-extend 在若干高内容档上取得较高 DINO-C；相应 DINO-S 或目标 Top-1 可能较弱。50% 配对训练只覆盖 teacher-pair fraction 单因素设定，不证明真实艺术终点路线，更没有 OmniStyle2 式去风格输入的配对监督。",
    "- R4-P-Mu-Std 是研究性优化器候选；它不是当前论文旧 P 的可靠全面替代。其 s=.85 的原始 Top-1 与基线近似相同，收益范围须看同源逐任务区间及同内容表。",
    "",
    "## 5. E/P 2×2 系统组合",
    "",
    "| P 端 | E 端 | 档位 | Cross C | Cross S | Cross Top-1 | LPIPS | Same Top-1 |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
for arm in ("R6-joint-B00", "R6-joint-B10", "R6-joint-B01", "R6-joint-B11"):
    for level in ("s060", "s085", "s100", "s125", "s150"):
        rows = get_rows("continuation", arm, level)
        vals = {k: mean(rows, k, True) for k in metrics}
        same_top = mean(rows, "target_top1", False)
        ptag = "原 P" if arm in ("R6-joint-B00", "R6-joint-B10") else "Mu-Std P"
        etag = "原 E" if arm in ("R6-joint-B00", "R6-joint-B01") else "续训 E"
        lines.append(f"| {ptag} | {etag} | {level} | {vals['dino_c']:.4f} | {vals['dino_s']:.4f} | {pct(vals['target_top1'])} | {vals['lpips']:.4f} | {pct(same_top)} |")
lines += [
    "",
    "B00 是原组合，B10 只替换 E，B01 只替换 P，B11 同时替换两边。四臂共同跑完，不是任何一臂都赢；特定档位的 Pareto 方向不一致，尤其较强风格端替换 P/E 后 Top-1 下降。",
    "",
    "## 6. 训练矩阵覆盖与决策",
    "",
    "| 阶段 | 变体组 | 实际覆盖 | 结果概览 |",
    "|---|---|---|---|",
    "| R2 P objectives | F0–F5、J0–J2 | P 目标/全批 Y/SWD/Jacobian 与 real-pool Y；F0–F4/J1 复用 pilot；F5/J0/J2 新续接 | 继续保留原版作为对照；F6/F7 可选执行器未实现；低步数上的单因素趋势没有显示整体替换优势。 |",
    "| R3 E objectives | F0、Cap、StyleRamp、F6b-S/D/H/SH/R、Pair50/25/10、F1/F2/F7 | 新的端点监督、pair fraction、raw50/100、LCN等；F0/Cap/StyleRamp 复用 pilot | 成功探索多项 E 目标；F4 因 20.28GB 峰值超过 18.50GB 限额而失败。配对真图 fraction 不是反向去风格真实 endpoint。 |",
    "| R4 P optimizer | O0–O6、Burn、Cosine、G0–G3、Muon、T1–T6、Weights | LR/β/调度/参数组/优化器/时间与 SWD 频率/EMA、online、tail-SWA | R4-P-Mu-Rel05 校准与申报目标不匹配，失败；研究候选 Mu-Std 有数据但综合证据不足以替换原 P。 |",
    "| R5 E optimizer | O0–O5、Burn、Cosine、G0/G1/G3、Muon、Weights | LR/β/调度/分组/Muon、EMA/online/SWA | E-SGD/Muon等均在 500/400 update 预算内验证；高内容点可动，但没有消除风格/质量权衡。 |",
    "| R6 extension/joint | P extension、E extension、B00/B10/B01/B11 | E 续训至 1000 updates；原/候选 E-P 组合各一 | P extension 因 resume 的声明 init/recipe/update count 校验不符而失败；四格系统评测完成。teacher probe/full 是有条件的未实现项，不算科学负结果。 |",
    "",
    "### 4090 已完成训练臂时长和显存",
    "",
    "下表是远端状态快照实际记录到的训练臂 wall time 与峰值 VRAM。复用 pilot 的训练臂不会伪造训练时长。",
    "",
    "| 臂 | 更新 | 训练分钟 | 峰值 VRAM (GB) | 状态 |",
    "|---|---:|---:|---:|---|",
]
for row in train_rows:
    lines.append(f"| {row['arm']} | {row['updates']} | {row['train_min'] if row['train_min'] is not None else '—'} | {row['peak_vram_gb'] if row['peak_vram_gb'] is not None else '—'} | {row['status']} |")

lines += [
    "",
    "### 失败、阻塞和未实现项",
    "",
    "| 项目 | 状态 | 记录原因 | 解释边界 |",
    "|---|---|---|---|",
]
for row in continuation["arms"]:
    if row["status"] not in ("FAILED", "UNIMPLEMENTED_OPTIONAL"):
        continue
    reason = row.get("error") or row.get("reason") or "未记录"
    boundary = "工程/实现缺口，不是科学失败" if row["status"] == "UNIMPLEMENTED_OPTIONAL" else "该次执行失败；不把它计为负质量结果"
    lines.append(f"| {row['name']} | {row['status']} | {reason.replace('|','/')} | {boundary} |")

lines += [
    "",
    "## 7. 论文使用建议",
    "",
    "1. 保持 V35 Final 的 E/P checkpoint 作为论文主结果。本轮指标没有证明换权重后形成稳定而全面的 Pareto 支配。",
    "2. 若讨论配方调优，明确写成 4090 上的新鲜优化器状态、短预算 continuation/finetune 搜索，训练集/随机种子和测试集筛选限制一并披露。不要把 R4 研究性 Muon 或 R5 高 LR winner 称为论文最优模型。",
    "3. 对候选的效应报告 matched-C bootstrap 表中的数值与 150-source 配对区间；禁止从报告汇总里的 continuation matched-C 区间直接复制，因为个别区间与原始行重算均值不一致。",
    "4. 不声称该实验完成了外部 Holdout 或 Artist-Disjoint 验证；当前完整判定只有 canonical test750（Cross600 + Same150）。",
    "",
    "## 8. 附件与可复核入口",
    "",
    f"- [机器可读完整结果、339 个逐评测均值、配对 CI、训练配置和状态](data/{json_out.name})。",
    "- [R4 Cross600 Pareto 图（PNG）](figures/r4_cross600_pareto.png) · [SVG](figures/r4_cross600_pareto.svg) · [交互式全档位图](figures/r4_pareto_interactive.html)。图中按实测点绘制，不用平滑插值伪造密网格。",
    "- [4090 实验汇总与同档 DINO-C—DINO-S 图表](figures/r4_recipe_tuning_triptych.png) · [DINO-C—Top-1 图表](figures/r4_recipe_tuning_triptych_top1.png)；原始三联图数据为同一 test750 下的实测点。",
    "- 原始 339 份逐任务 JSON 与 SHA-256 清单：`runs/r4_recipe_tuning_20261130/source_evidence/r4_1_evidence/`（pilot 73、continuation 230、权重候选 36）。",
    "- 远端总状态：`runs/r4_recipe_tuning_20261130/r4_1_remote_summary.json`；pilot 行级状态：`runs/r4_recipe_tuning_20261130/source_evidence/r4_1_evidence/reports/pilot_REPORT.json`。",
    "- 集群现场核查：2026-11-30 18:58（北京时间）4090 显存占用约 15 MiB、利用率 0%，未见 R4/R5/R6 worker；原始队列处于终态。",
    "- **本机 0.01 密扫另列：** `runs/dense_knob_paper_local_20261130/` 是 RTX 4070 Laptop 任务，不是 4090 R4.1。最后可验证的归档 snapshot 为 65/167、48,750 task scores、E 64/76、P 1/91，归档日志 ETA=2026-11-30 21:45 UTC；目前本机 4070 有 49% GPU 利用率和约 2996 MiB 显存占用，但当时任务 PID 10988 已不在进程表中，后续续跑状态未经确认。不要把 65 点报告写成 167 点全完成。",
    "- 与 4090 R4.1 无关、不要混入 R4 数值的本机密扫：`runs/dense_knob_paper_local_20261130/`。该任务曾记为 65/167 点、约 48,750 次任务评分，运行设备为 RTX 4070 Laptop；本报告未将其视为 4090 结果，也未把其 ETA 与 R4 续接混合。",
    "",
    "## 9. 计算与复现口径",
    "",
    "逐任务 rows 先验证 SHA-256、canonical 750 task_id、task source/target、600/150 标签，再计算均值。CI 是 2,000 次 bootstrap、采样单位为 150 个 source cluster、随机种子 20261129（Cross600）/20261130（Same150）。Matched-C 插值在每个 task 上按相邻档的共同权重组合 DINO-C、DINO-S、CSD Top-1 和 LPIPS，因此区间覆盖同一 source 下的任务变化；它只用于诊断同内容位置趋势。汇总 JSON 自带 paired_delta 字段没有被用来替代该次重算。",
    "",
    "本报告没有覆盖未实现的 F6/F7 synthetic-Q/粗噪声条件、完整 teacher ceiling 方案，也没有跑 Artist-Disjoint/Holdout；它对本轮实际测试矩阵和归档文件的状态做完整交代。",
    "",
]
# Draw the R4 measured frontiers on a clean copy; leave frozen paper figures untouched.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES.mkdir(parents=True, exist_ok=True)
def plot_scope(metric: str, ylabel: str, suffix: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    for branch, color, marker in (("P", "#c9493c", "o"), ("E", "#16845c", "s")):
        branch_records = [r for r in records if r["core"] == branch and
                          r["level"] in (("s060", "s085", "s125") if branch == "P" else ("l050", "l060", "l075"))]
        base = [r for r in branch_records if r["arm"].startswith("R0-")]
        ax.plot([r["cross600"]["dino_c"] for r in base],
                [100*r["cross600"]["target_top1"] if metric == "top1" else r["cross600"][metric] for r in base],
                marker+"-", color=color, linewidth=2.0, markersize=6, label=f"Original {branch}")
        cand = [r for r in records if r["core"] == branch and r["arm"].startswith(("R2-", "R3-", "R4-", "R5-", "R6-"))]
        ax.scatter([r["cross600"]["dino_c"] for r in cand],
                   [100*r["cross600"]["target_top1"] if metric == "top1" else r["cross600"][metric] for r in cand],
                   s=20, alpha=.22, color=color, label=f"R4.1 {branch} variants ({len(cand)} rows)")
        full = base + cand
        pareto=[]
        for r in full:
            y=100*r["cross600"]["target_top1"] if metric == "top1" else r["cross600"][metric]
            dominated=False
            for other in full:
                oy=100*other["cross600"]["target_top1"] if metric == "top1" else other["cross600"][metric]
                if other is not r and other["cross600"]["dino_c"] >= r["cross600"]["dino_c"] and oy >= y and (other["cross600"]["dino_c"] > r["cross600"]["dino_c"] or oy > y):
                    dominated=True; break
            if not dominated: pareto.append(r)
        pareto.sort(key=lambda r:r["cross600"]["dino_c"], reverse=True)
        ax.plot([r["cross600"]["dino_c"] for r in pareto],
                [100*r["cross600"]["target_top1"] if metric == "top1" else r["cross600"][metric] for r in pareto],
                "--", color=color, linewidth=1.2, alpha=.9, label=f"Measured {branch} nondominated points")
    ax.set_xlabel("DINO-C (Cross600)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    ax.set_title("R4.1 4090 candidates vs original checkpoints")
    fig.text(.5,-.02,"Real measured test750 rows. Same test set was used to select variants; frontier is exploratory, not independent validation. No smoothing/interpolation.",ha="center",fontsize=8)
    fig.savefig(FIGURES/f"r4_recipe_tuning_triptych_{suffix}.png",dpi=220,bbox_inches="tight")
    fig.savefig(FIGURES/f"r4_recipe_tuning_triptych_{suffix}.svg",bbox_inches="tight")
    plt.close(fig)
plot_scope("dino_s", "DINO-S (Cross600)", "dinos")
plot_scope("top1", "CSD Top-1 (%) (Cross600)", "top1")
interactive_data={"scope":"Cross600", "protocol":{"total":750,"cross":600,"same":150},
                  "points":[{"name":r["arm"],"level":r["level"],"core":r["core"],
                              "dino_c":r["cross600"]["dino_c"],"dino_s":r["cross600"]["dino_s"],
                              "top1_pct":100*r["cross600"]["target_top1"],"lpips":r["cross600"]["lpips"],
                              "family":r["family"]} for r in records],
                  "note":"Every mark is a measured work point. Same test750 used for candidate screening."}
(FIGURES/"r4_pareto_data.json").write_text(json.dumps(interactive_data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
points_json=json.dumps(interactive_data,ensure_ascii=False)
(FIGURES/"r4_pareto_interactive.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>R4 measured Pareto points</title><style>body{{font:14px Arial,sans-serif;max-width:1000px;margin:20px auto;color:#263746}}canvas{{width:100%;height:520px;border:1px solid #ddd}}label{{margin-right:16px}}</style><h2>R4.1 measured Cross600 work points</h2><p>Toggle P/E or frontier visibility. Points are measured at the shown knob. No smoothing or interpolation. Candidates were screened on this same test set.</p><label><input type="checkbox" id="p" checked>P-Core</label><label><input type="checkbox" id="e" checked>E-Core</label><label><input type="checkbox" id="f" checked>Measured non-dominated set</label><br><canvas id="c" width="1000" height="540"></canvas><div id="tip"></div><script>const D={points_json};const c=document.getElementById("c"),x=c.getContext("2d"),tip=document.getElementById("tip");function draw(){{x.clearRect(0,0,c.width,c.height);const a=D.points.filter(p=>document.getElementById(p.core.toLowerCase()).checked),pad=65,W=870,H=420,mins=[Math.min(...a.map(p=>p.dino_c)),Math.min(...a.map(p=>p.dino_s))],maxs=[Math.max(...a.map(p=>p.dino_c)),Math.max(...a.map(p=>p.dino_s))];const sx=v=>pad+(v-mins[0])/(maxs[0]-mins[0]||1)*W,sy=v=>pad+H-(v-mins[1])/(maxs[1]-mins[1]||1)*H;x.strokeStyle="#738092";x.beginPath();x.moveTo(pad,pad);x.lineTo(pad,pad+H);x.lineTo(pad+W,pad+H);x.stroke();x.fillText("DINO-C",pad+W/2,pad+H+35);x.save();x.translate(20,pad+H/2);x.rotate(-Math.PI/2);x.fillText("DINO-S",0,0);x.restore();for(const core of ["P","E"]){{const pts=a.filter(p=>p.core===core),col=core==="P"?"#c9493c":"#16845c";x.fillStyle=col;for(const p of pts){{x.globalAlpha=p.family==="pilot"?.35:.45;x.beginPath();x.arc(sx(p.dino_c),sy(p.dino_s),3,0,7);x.fill()}}x.globalAlpha=1;if(document.getElementById("f").checked){{const front=pts.filter(p=>!pts.some(q=>q!==p&&q.dino_c>=p.dino_c&&q.dino_s>=p.dino_s&&(q.dino_c>p.dino_c||q.dino_s>p.dino_s))).sort((u,v)=>v.dino_c-u.dino_c);x.strokeStyle=col;x.setLineDash([6,4]);x.beginPath();front.forEach((p,i)=>i?x.lineTo(sx(p.dino_c),sy(p.dino_s)):x.moveTo(sx(p.dino_c),sy(p.dino_s)));x.stroke();x.setLineDash([])}}}}c.onmousemove=e=>{{const r=c.getBoundingClientRect(),mx=(e.clientX-r.left)*c.width/r.width,my=(e.clientY-r.top)*c.height/r.height;let best=null,bd=100;for(const p of D.points.filter(q=>document.getElementById(q.core.toLowerCase()).checked)){{const dx=pad+(p.dino_c-Math.min(...a.map(z=>z.dino_c)))/(Math.max(...a.map(z=>z.dino_c))-Math.min(...a.map(z=>z.dino_c))||1)*870-mx,dy=pad+420-(p.dino_s-Math.min(...a.map(z=>z.dino_s)))/(Math.max(...a.map(z=>z.dino_s))-Math.min(...a.map(z=>z.dino_s))||1)*420-my,d=Math.hypot(dx,dy);if(d<bd){{best=p;bd=d}}}}tip.textContent=best&&bd<15?best.core+" "+best.name+" "+best.level+" | C="+best.dino_c.toFixed(4)+" S="+best.dino_s.toFixed(4)+" Top-1="+best.top1_pct.toFixed(2)+"% LPIPS="+best.lpips.toFixed(4):"Hover a point to inspect its measured metrics."}};draw();document.querySelectorAll("input").forEach(i=>i.onchange=draw)</script></html>""",encoding="utf-8")
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(json.dumps({"report": str(REPORT), "json": str(json_out), "evals": len(records),
                  "rows": len(records) * 750, "paired_exact": len(exact), "matched": len(matched),
                  "training_arms": len(train_rows), "report_lines": len(lines),
                  "sha_manifest": data["source_manifest_sha256"], "joint_s150": {
                      "baseline": base_joint_summary, "candidate": new_joint_summary,
                      "delta_top1_ci": joint_delta["target_top1"]}}, ensure_ascii=False, indent=2))
