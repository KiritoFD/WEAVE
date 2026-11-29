# REVIEW_S1｜3060 第一片状态与结果

更新时间：2026-11-29。S1 的 3060 GPU 队列已结束；S1 主结果仍来自开发用 `tasks_750`，不称独立盲测。2026-11-29 补充的 CPU 分析只复用已保存逐任务行，没有重新生成图像。F1 旧汇总仅作为历史摘要保留，原始冻结合同缺失时不作当前复核结果。

## 已完成证据

- A0 远端清单已生成于 WSL 的 `runs/paper_evidence_r3/s1/A0_manifest.json`；规范 test750 为 600 Cross + 150 Same。F7 只按指定产物目录盘点，不重跑。
- Same150 Identity / A0→S10 / StyleGallery 输出已逐图评分。SG Same150 复用 150/150 输出。逐任务来源：`runs/paper_evidence_r3/s1/same150/per_task.json`。
- Identity 是像素级 sanity control；A0→S10 是重建下界。A3 的 Same150 结果不是独立泛化。更完整统计现在在 `evidence/a3_same150_all_local_formal_arms.json`：31 个模型臂及控制项覆盖完整 Same150，逐指标覆盖单列，所有 94 个可配对对比使用精确 task ID 与源图簇 bootstrap。

| Same150 臂 | n | DINO-C | LPIPS | 灰度 SSIM | Target Top-1 |
|---|---:|---:|---:|---:|---:|
| identity | 150 | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 98.00% |
| reconstruction | 150 | 0.9614 [0.9569, 0.9654] | 0.0843 | 0.7482 | 96.67% |
| StyleGallery | 150 | 0.7065 [0.6799, 0.7332] | 0.4812 | 0.4712 | 96.00% |

## 配对统计状态

- 精确 task_id 配对比较 360 条；按源图聚类 bootstrap，2000 次。冻结 P8/P9 的 compact 行投影仅有 DINO-C、DINO-S、Top-1；已恢复的 P8 s=.85/1.00 原始评分包含逐任务 LPIPS，A2 等内容 P 分支与 A3 已使用并核对 SHA。其他缺项不按零处理，不从聚合均值补造。
- 逐任务外部行来自 StyleGallery、Qwen、Hist2Style；StyTr2、AesPA、StyleShot 和 Seedream 仅保留聚合可用性，未构造逐任务对。
- 详情见 `paired_test750.json`、`matched_content_ci.json`、`comparison_coverage.csv`。

### A2 固定内容 bootstrap（2026-11-29 补算）

新增逐 draw 分析见 [`evidence/a2_matched_content_drawwise_existing.json`](evidence/a2_matched_content_drawwise_existing.json)。E/P 分支各自按旋钮顺序只检验实际相邻工作点；每次按 150 个源图簇重采样，重复簇保留重复权重，C 锚插值权重在 DINO-S / Top-1 / LPIPS 间共享。不得把插值当成真实运行模型点。

| 分支 | 实测括区 | 指标 | 相对 StyleGallery 的等内容差 | 95% CI | 有效 draw |
|---|---|---|---:|---|---:|
| P | s=.85→1.00 | DINO-C | 0.0000 | [-0.0000, 0.0000] | 2000/2000 |
| P | s=.85→1.00 | DINO-S | -0.0211 | [-0.0288, -0.0136] | 2000/2000 |
| P | s=.85→1.00 | Top-1 | +10.05pp | [+7.08pp, +13.01pp] | 2000/2000 |
| P | s=.85→1.00 | LPIPS | +0.0092 | [-0.0046, +0.0234] | 2000/2000 |
| E | l=.90→1.00 | DINO-C | 0.0000 | [-0.0000, 0.0000] | 2000/2000 |
| E | l=.90→1.00 | DINO-S | -0.0628 | [-0.0702, -0.0558] | 2000/2000 |
| E | l=.90→1.00 | Top-1 | +8.96pp | [+5.64pp, +12.25pp] | 2000/2000 |
| E | l=.90→1.00 | LPIPS | — | — | 0/2000 |

LPIPS 保持缺失，因为该 E 分支可用原始逐任务行不含 LPIPS；没有用汇总数补造。所有固定点 paired rows 仍是开发集比较。Qwen 的固定点结果不是三个指标都显著：P s=.72 的 DINO-C CI 跨零，E l=.75 的 DINO-S 和 Top-1 CI 跨零，因此不宣称联合三指标支配。

### A3 Same150 全臂摘要

| 正式臂 | DINO-C | C P10 | LPIPS | LPIPS P90 | Top-1 | 灰度 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| Identity | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 98.00% | 1.0000 |
| A0→S10 重建 | 0.9614 | 0.9406 | 0.0843 | 0.1345 | 96.67% | 0.7482 |
| StyleGallery | 0.7065 | 0.4549 | 0.4812 | 0.6299 | 96.00% | 0.4712 |
| P8 s=.85 | 0.8293 | 0.7393 | 0.3286 | 0.4753 | 96.00% | — |
| P8 s=1.00 | 0.7218 | 0.5911 | 0.4030 | 0.5613 | 94.67% | — |
| P8 s=1.50 | 0.5372 | 0.3098 | — | — | 97.33% | — |
| S3 Optimized E .75 | 0.9387 | 0.8834 | 0.1302 | 0.2352 | 98.00% | — |
| S3 Optimized P .72 | 0.8690 | 0.7872 | 0.2931 | 0.4395 | 97.33% | — |

P8/P9 历史臂除 P8 s=.85/1.00 外没有可核验逐任务 LPIPS，S3 评分文件也未保存灰度 SSIM；表中留空。31 臂全表、各自可用指标和对真实 A0→S10 重建的源簇配对 CI 见 A3 JSON。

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
- 四档相对SG的Instance-DINO-S source-cluster paired差均为负，95% CI不跨零。tau=.80的Target Top-1 paired CI跨零，不能称显著相同或更好。本轮补统计撤回最初 Same150 scorer 错标为 Instance-CSD 的目标原型分数；正确实例余弦见 S2 的同参考输出重评分。
- 这是开发用test750中的Same150，不代表Artist-Holdout泛化；Bank-DINO-S是画派bank指标，不是实例相似度。

## 明确未完成 / S2 接续

- **F1 原始身份合同缺失。** 本地只有旧 `runs/paper_audit/f1_summary.json`，记录过 150 源、38 位画家及 12 臂聚合数；没有 `artist_holdout_750_spec.pt`、selected records、原始 RGB/latent、逐任务行或参考 manifest。按 `f1_artist_holdout.py`，spec 的名单由训练集、V36 curation manifest、test750 和 reference 集合的交叉排除及固定 seed 选择生成；只靠汇总无法重建同一名单。定向检查的本地、3060 `/mnt/i` 与 `/mnt/f`、4090 `/root/Workspace` 均未找到 spec/audit/raw。不得重抽或把旧汇总说成已复核的外部结果。
- 3060 使用本地 Git 管理后同步的代码副本；是否含 `.git` 不能证明 F1 数据可否恢复。定向位置尚未恢复原始 F1 身份合同；旧检查另记录过 StyleGallery SD1.5/LCM 权重缺项，这属于模型部署问题，与冻结名单缺失分别记录。SG 原始闭集 750 图像和评分可用于已有开发集统计。
- F1 的完成时间与源图画家身份均不成立为本轮新增证据；旧摘要数字应标注为未经当前原始合同复核的历史报告，LPIPS 也不能补写新 CI。
- A2/A3 已用可复用逐任务行补算，但仅限开发用 test750。不能据此声称独立 Artist-Holdout 泛化。
- S2 B2 已补为四个同真实参考 V36 tau 臂的全 750 任务，B3 .85/1.00 四格也已核验；详见 [REVIEW_S2.md](REVIEW_S2.md)。



## 最终指标覆盖复核

31 个臂及控制项均覆盖规范 Same150 的 150 个任务和 150 个源簇。逐指标完整覆盖项数：DINO-C、Top-1、Bank-DINO-S 各 31；LPIPS 13；灰度 SSIM 3；Instance-DINO-S 7；有效 Instance-CSD 4（V36 同参考 S2 导出）。Identity/重建/SG 原始 scorer 将目标 CSD 原型分数错标为 inst_csd，本轮保留源 JSON 但撤下该字段，并修复后续评分实现；未额外生成图像。94 个相对重建的配对 CI 均用精确 Same150 IDs。

## 本次补齐实现与图表

独立 F1 修复入口 `python -m exp.paper_evidence.lpips_repair --dry-run` 已实现，严格验证原 spec、150 源/38 画家/750 任务、raw 与旧 eval。真实预检在缺少原 spec 处退出，没有构造替代集；因此仍无新的 F1 LPIPS 结果。修复执行后仅另写版本化 eval 和 provenance，旧汇总保留旧分数。报告生成器现写 runs 内的 queue snapshot，避免续跑覆盖人工审阅的 REVIEW 文档。

F1 的 CPU 同参考身份清单导出器 `exp.paper_evidence.f1_reference_contract`、F1 行级统计入口 `exp.paper_evidence.f1_statistics` 也已准备好。前者只接受原始 frozen spec、audit 与 V36 有序参考 cache，逐条校验原始 RGB/索引/hash；后者只接受明确的完整候选/基线 eval，输出 source-150、artist-38 cluster CI 与 artist-macro。当前原始 spec、audit、V36 cache 仍不可用；工具通过源码合同和人工合同测试，不代表已有 F1 实测结果。

S1 等内容 CI、Same150 可用 C/LPIPS 与 enc20 敏感性合并于 [R3 诊断矢量图](../performance/figures/r3_evidence_diagnostics.svg)。本节与前文 Same150 SG 表沿用 S1 原合同；S2 对 SG 原输出采用与 V36 相同的 center-crop/bilinear 输入重新评分，数值见 [REVIEW_S2](REVIEW_S2.md)，两个评分合同不混用。
