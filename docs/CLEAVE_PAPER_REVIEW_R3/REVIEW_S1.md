# REVIEW_S1｜3060 第一片状态与结果

更新时间以本报告文件时间为准。测试集 `tasks_750` 曾参与开发，因此本片配对统计不能称独立盲测。所有数字来自保存的逐任务数据；缺失项明确保留。

## 已完成证据

- A0 远端清单已生成于 WSL 的 `runs/paper_evidence_r3/s1/A0_manifest.json`；规范 test750 为 600 Cross + 150 Same。F7 只按指定产物目录盘点，不重跑。
- Same150 Identity / A0→S10 / StyleGallery 输出已逐图评分。SG Same150 复用 150/150 输出。逐任务来源：`runs/paper_evidence_r3/s1/same150/per_task.json`。
- Identity 是像素级 sanity control；A0→S10 是重建下界。A3 的 Same150 结果不是独立泛化。

| Same150 臂 | n | DINO-C | LPIPS | 灰度 SSIM | Target Top-1 |
|---|---:|---:|---:|---:|---:|
| identity | 150 | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 98.00% |
| reconstruction | 150 | 0.9614 [0.9569, 0.9654] | 0.0843 | 0.7482 | 96.67% |
| StyleGallery | 150 | 0.7065 [0.6799, 0.7332] | 0.4812 | 0.4712 | 96.00% |

## 配对统计状态

- 精确 task_id 配对比较 360 条；按源图聚类 bootstrap，2000 次。冻结 P8/P9 原始记录只有 DINO-C、DINO-S、Top-1，没有 LPIPS，因此 LPIPS 不在 P8/P9 跨行比较（源记录无该指标），缺项不按零处理；不从跨评测版本的汇总值补造。
- 逐任务外部行来自 StyleGallery、Qwen、Hist2Style；StyTr2、AesPA、StyleShot 和 Seedream 仅保留聚合可用性，未构造逐任务对。
- 详情见 `paired_test750.json`、`matched_content_ci.json`、`comparison_coverage.csv`。

## 同原始参考 V36 Same150

- 四档 tau × 150 Same150 任务已完成；训练权重冻结，五张真实 SG 原始参考逐图 SHA 与 A0 latent/1561D 提取合同固定。分数见 `runs/paper_evidence_r3/matched_one/matched_one_metrics.json`。
| tau | DINO-C | Bank-DINO-S | Instance-DINO-S | Instance-CSD | LPIPS | Top-1 |
|---:|---:|---:|---:|---:|---:|---:|
| .35 | 0.6097 | 0.6253 | 0.5056 | 0.4265 | 0.5486 | 76.67% |
| .50 | 0.6657 | 0.6276 | 0.4951 | 0.4173 | 0.5346 | 83.33% |
| .65 | 0.7628 | 0.6314 | 0.4751 | 0.4232 | 0.5252 | 87.33% |
| .80 | 0.8354 | 0.6247 | 0.4490 | 0.4421 | 0.5165 | 93.33% |

同任务 ID 的 source-cluster paired bootstrap（V36−SG，n=150；SG的原始固定参考与V36一致）：
- Matched_One_35 inst_dino_s: Δ=-0.0502, 95% CI [-0.0681, -0.0328]
- Matched_One_35 dino_c: Δ=-0.0968, 95% CI [-0.1201, -0.0729]
- Matched_One_35 dino_s: Δ=-0.0316, 95% CI [-0.0485, -0.0148]
- Matched_One_35 target_top1: Δ=-0.1933, 95% CI [-0.2668, -0.1133]
- Matched_One_35 lpips: Δ=+0.0675, 95% CI [+0.0418, +0.0922]
- Matched_One_50 inst_dino_s: Δ=-0.0607, 95% CI [-0.0779, -0.0439]
- Matched_One_50 dino_c: Δ=-0.0408, 95% CI [-0.0658, -0.0159]
- Matched_One_50 dino_s: Δ=-0.0292, 95% CI [-0.0457, -0.0135]
- Matched_One_50 target_top1: Δ=-0.1267, 95% CI [-0.2000, -0.0533]
- Matched_One_50 lpips: Δ=+0.0534, 95% CI [+0.0262, +0.0795]
- Matched_One_65 inst_dino_s: Δ=-0.0807, 95% CI [-0.0975, -0.0639]
- Matched_One_65 dino_c: Δ=+0.0564, 95% CI [+0.0319, +0.0798]
- Matched_One_65 dino_s: Δ=-0.0254, 95% CI [-0.0391, -0.0123]
- Matched_One_65 target_top1: Δ=-0.0867, 95% CI [-0.1467, -0.0333]
- Matched_One_65 lpips: Δ=+0.0441, 95% CI [+0.0164, +0.0712]
- Matched_One_80 inst_dino_s: Δ=-0.1068, 95% CI [-0.1248, -0.0896]
- Matched_One_80 dino_c: Δ=+0.1289, 95% CI [+0.1062, +0.1507]
- Matched_One_80 dino_s: Δ=-0.0322, 95% CI [-0.0470, -0.0176]
- Matched_One_80 target_top1: Δ=-0.0267, 95% CI [-0.0667, +0.0067]
- Matched_One_80 lpips: Δ=+0.0353, 95% CI [+0.0074, +0.0622]

## 结果解释边界

- Same150的四档使用同一组SHA已核实的原始SG RGB参考。tau从.35到.80时DINO-C从.610升至.835，Bank-DINO-S约为.625，Instance-DINO-S从.506降至.449；内容保留增强时，指定实例相似度下降。
- 四档相对SG的Instance-DINO-S source-cluster paired差均为负，95% CI不跨零。tau=.80的Target Top-1 paired CI跨零，不能称显著相同或更好。SG历史逐任务文件没有Instance-CSD，保持缺失。
- 这是开发用test750中的Same150，不代表Artist-Holdout泛化；Bank-DINO-S是画派bank指标，不是实例相似度。

## 明确未完成 / S2 接续

- F1 原始 `artist_holdout_750_spec.pt`、38 艺术家审计和有效 manifest 不在本机仓库或指定 F7 资产目录。不能在未验证原始名单/顺序前构造替代F1，也不能将闭集 SG750 改称 Artist-Holdout。
- StyleGallery 本地存在闭集 test750 输出与逐任务评分；其 checkpoint 目录中的 SD1.5 基座曾核验为断链，因此不能恢复独立 F1 生成。
- A4 Artist-Holdout SG 750 和 A5 实例分数未开始。要恢复 F1，需取得原spec与selected_records；spec 不存在时不得重抽。
- A2 的主集是开发中 test750；本轮报告效应量及CI，不据此声称对独立 holdout 泛化。
- S2候选只在原F1 spec恢复后进入独立SG 750；否则将F1记为缺项。B2同参考V36全750仅有Same150部分已完成，Cross600须在S2复用已锁定合同续接。S2另按 `04_3060_S2_10H.md` 复核容量×起点因子四格的checkpoint与完整逐任务覆盖。


