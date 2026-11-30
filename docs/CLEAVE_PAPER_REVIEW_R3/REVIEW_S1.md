# REVIEW_S1｜3060 第一片与独立F1最终验收

**2026-11-30 12:14接续：** F1现已完成15臂统一评分、30组配对、均衡190描述性分析、分支等内容分析、两个错参考控制及独立Pareto；最终报告`status=complete`、`missing_gates=[]`。12核心臂9,000张及3基线2,250张均已完成，不再生成。完整source/artist CI与合同见[正式F1报告数据](evidence/f1_final_report.json)，当前执行队列见[实验矩阵](EXPERIMENT_MATRIX_STATUS.md)。

F1为确定性重建的150源、38画家、29源画派、750全跨任务。原历史spec字节未复原，因此这是新的独立验收；不称历史结果逐字节复现。输入spec SHA `fba7759f419357254c03180279f66ef9ff9c6429f8b2f6bbb0d678514a1ea71f`。均衡190在生成后晚冻结，仅作描述性分析。各已审计训练/参考/test重叠为0。

| Fresh F1统一评分（每臂750） | DINO-C | Bank-DINO-S | 目标Top-1 | LPIPS | Inst-DINO-S | Inst-CSD |
|---|---:|---:|---:|---:|---:|---:|
| F1_CLEAVE_E_l050 | 0.8640 | 0.4564 | 47.20% | 0.3051 | 0.2778 | 0.1719 |
| F1_CLEAVE_E_l075 | 0.7945 | 0.4952 | 54.93% | 0.3657 | 0.3055 | 0.1734 |
| F1_CLEAVE_E_l100 | 0.6304 | 0.5327 | 73.07% | 0.5355 | 0.3367 | 0.1735 |
| F1_CLEAVE_PE_s060 | 0.8210 | 0.4942 | 54.13% | 0.4042 | 0.3035 | 0.1746 |
| F1_CLEAVE_PE_s085 | 0.7071 | 0.5522 | 63.07% | 0.4854 | 0.3415 | 0.1750 |
| F1_CLEAVE_PE_s100 | 0.5975 | 0.5932 | 72.13% | 0.5496 | 0.3689 | 0.1817 |
| F1_CLEAVE_PE_s150 | 0.3987 | 0.6183 | 93.87% | 0.7036 | 0.3889 | 0.2064 |
| F1_CLEAVE_PE_s100_wrong | 0.6005 | 0.5167 | 11.33% | 0.5491 | 0.3586 | 0.1746 |
| F1_CLEAVE_One_t35 | 0.3976 | 0.5356 | 66.00% | 0.6833 | 0.3769 | 0.3407 |
| F1_CLEAVE_One_t50 | 0.5181 | 0.5182 | 56.93% | 0.5923 | 0.3511 | 0.2926 |
| F1_CLEAVE_One_t65 | 0.7254 | 0.4961 | 42.27% | 0.4870 | 0.3167 | 0.2609 |
| F1_CLEAVE_One_t50_wrong | 0.5282 | 0.4414 | 11.60% | 0.5877 | 0.3475 | 0.3026 |
| F1_StyTr2 | 0.7657 | 0.4669 | 50.93% | 0.5603 | 0.3161 | 0.3463 |
| F1_AesPA | 0.5967 | 0.4841 | 43.47% | 0.5885 | 0.3405 | 0.3192 |
| F1_StyleGallery | 0.6994 | 0.5528 | 53.47% | 0.5078 | 0.4097 | 0.3615 |

F1等内容P−SG：目标Top-1 +10.24pp，Bank-DINO-S +.00231，LPIPS −.01783。E−SG：目标Top-1 +11.98pp，但Bank-DINO-S −.03578。不能写全面风格支配。One−SG的同参考Inst-DINO-S −.08863、Inst-CSD −.09662；保留独立域负结果，不追加机制训练。插值与bootstrap只在各分支的实际相邻括区内进行，详细CI与有效draw比例见报告。

AesPA继续披露官方损坏t7的替代VGG来源及不可证明部分，见[资产合同](evidence/f1_external_baseline_assets.json)。独立F1图已加入总Pareto HTML的独立分区，不混开发Cross600和旧Holdout。

V36真实RGB→RGB测速已完成：B1/B4的新参考P50分别424.1/387.3ms每图，已编码参考P50为331.2/312.4ms每图；各配置25次正式计时，实际P-Core NFE为6（按forward计数）。初始化、参考cache构建、P95与显存均单列在[测速数据](evidence/v36_rgb_efficiency.json)。CPU标量亮度偏置错误已修正，失败部分保留在3060，未冒充成功计时。

当前只剩N0/N1视觉评价。Qwen3-VL-8B的旧传输和修正传输两轮均实际完成24次控制并拒绝，正式票0；[v2记录](evidence/n0_qwen3_v2_rejected.json)与[v3记录](evidence/n0_qwen3_v3_rejected.json)均保留。已按用户原计划将Qwen2.5-VL-7B备选挂到持久tmux，12:14权重稳定下载中，随后自动独立N0、通过后正式盲评和导出。样本、rubric及门槛保持不变，负结果不因换裁判被删去。详见[视觉与效率协议](REVIEW_N1_3060.md)。

## 已完成证据

- A0 远端清单已生成于 WSL 的 `runs/paper_evidence_r3/s1/A0_manifest.json`；规范 test750 为 600 Cross + 150 Same。F7 只按指定产物目录盘点，不重跑。
- Same150 Identity / A0→S10 / StyleGallery 输出已逐图评分。SG Same150 复用 150/150 输出。逐任务来源：`runs/paper_evidence_r3/s1/same150/per_task.json`。
- Identity 是像素级 sanity control；A0→S10 是重建下界。A3 的 Same150 结果不是独立泛化。更完整统计现在在 `evidence/a3_same150_all_local_formal_arms.json`：36 个模型臂及控制项，其中 35 个覆盖完整 Same150，StyleShot 覆盖 149 个任务；127 个可配对对比使用精确 task ID 与源图簇 bootstrap。

| Same150 臂 | n | DINO-C | LPIPS | 灰度 SSIM | Target Top-1 |
|---|---:|---:|---:|---:|---:|
| identity | 150 | 1.0000 [1.0000, 1.0000] | 0.0000 | 1.0000 | 98.00% |
| reconstruction | 150 | 0.9614 [0.9569, 0.9654] | 0.0843 | 0.7482 | 96.67% |
| StyleGallery | 150 | 0.7065 [0.6799, 0.7332] | 0.4812 | 0.4712 | 96.00% |

## 配对统计状态

- 精确 task_id 配对比较现为 744 条；按源图聚类 bootstrap，2000 次。六种有逐任务行的外部方法各 124 项，涵盖可用 DINO-C/S、Top-1 及部分 LPIPS。冻结 P8/P9 的 compact 行投影仅有 DINO-C、DINO-S、Top-1；已恢复的 P8 s=.85/1.00 原始评分包含逐任务 LPIPS，A2 等内容 P 分支与 A3 已使用并核对 SHA。其他缺项不按零处理，不从聚合均值补造。
- 逐任务外部行来自 StyleGallery、Qwen、Hist2Style，以及本轮归档 RGB 重评分的 StyleShot、StyTr2、AesPA。后三种共 2,245 张归档输出逐图 SHA 同步至 3060 后评分，没有重生成；StyleShot 为 745=596 Cross+149 Same，缺失的 5 个任务属于同一源簇。Seedream 仍只有聚合可用性。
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

P8/P9 历史臂除 P8 s=.85/1.00 外没有可核验逐任务 LPIPS，S3 评分文件也未保存灰度 SSIM；表中留空。36 臂全表、各自可用指标和对真实 A0→S10 重建的源簇配对 CI 见 A3 JSON。

### 归档基线重评分与等内容补充

输入为保存的 D5-512 JPEG，源图与输出沿 Evaluator V2 直接 BICUBIC resize 到 512²，并使用冻结裁判。StyleShot 的 23 张输出原尺寸不是 512²，原尺寸和 resize 状态已逐行记录。该合同独立保存，不与旧汇总、S2 center-crop/bilinear 合同拼接。以下比较使用双方共有的规范任务 ID；这是开发集分析，不是独立 Artist-Holdout。

| Cross 归档重评分 | n | DINO-C | DINO-S | Top-1 | LPIPS |
|---|---:|---:|---:|---:|---:|
| StyleShot | 596 | .35908 | .57824 | 93.46% | .77131 |
| StyTr2 | 600 | .70256 | .41441 | 37.83% | .73904 |
| AesPA | 600 | .60516 | .46797 | 31.50% | .63109 |

P/E 各自沿实测旋钮相邻括区逐 draw 插值，同一内容权重用于全部指标。差值均为 CLEAVE−baseline，95% CI 为源簇 bootstrap 边际区间。

| 等内容对比 | 分支 | ΔDINO-S [95% CI] | ΔTop-1 [95% CI] | 有效 draw |
|---|---|---|---|---:|
| StyleShot | P | +.01150 [−.00170,+.02481] | −3.69pp [−6.76,−.83pp] | 1817/2000；仅描述 |
| StyleShot | E | 无相邻实测括区 | 无括区 | 0/2000 |
| StyTr2 | P | +.08988 [+.07965,+.09979] | +15.30pp [+10.46,+19.99pp] | 2000/2000 |
| StyTr2 | E | +.05832 [+.04909,+.06772] | +10.45pp [+5.58,+15.22pp] | 2000/2000 |
| AesPA | P | +.07350 [+.06287,+.08380] | +31.74pp [+27.28,+36.05pp] | 2000/2000 |
| AesPA | E | +.03109 [+.02131,+.04127] | +30.68pp [+26.75,+34.54pp] | 2000/2000 |

StyleShot P 的 90.85% 有效 draw 低于预设 95% 门槛，不作主推断。AesPA P 的等内容 ΔLPIPS 为 −.06153 [−.08073,−.03949]；其余表中比较无共同逐行 LPIPS，保持缺失。固定 P s=1.25 对 StyleShot 的 ΔC +.10872 [.08651,.13069]、ΔS −.00303 [−.01791,.01190]、ΔTop-1 −12.75pp [−16.78,−8.56pp]，不能称双轴风格优势或全面支配。

新增 Same 统计：Qwen、Hist2Style、StyTr2、AesPA 各 n=150，StyleShot n=149。DINO-C/LPIPS 分别为 .85080/.49400、.93638/.32307、.79876/.60350、.71077/.53996、.53612/.71748。全部逐行 ECDF 与强度扫描见 [Same150 保真图](../performance/figures/r3_same150_fidelity.svg)。完整固定点与等内容 CI、SHA 和缺失任务见 [归档比较](evidence/baseline_comparisons.json)、[归档等内容](evidence/baseline_equal_content.json)。完整 StyTr2/AesPA 750 点已纳入统一 Pareto；StyleShot 的 745 点不作为完整 Cross600 点纳入。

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

- F1核心生成与原生评分完成；统一完整评分、LPIPS/实例合同、三种外部同参考750和配对CI、190均衡子集及独立Pareto报告继续执行。
- 原历史spec字节未恢复；恢复输入重建的fresh合同与旧summary分开保存。已取得新的150源/38画家审计，不能再将“没有原spec”写成当前没有可运行输入。
- S2 B2已完成四个同真实参考V36 tau臂×750，B3 .85/1.00四格已核验；详见 [REVIEW_S2.md](REVIEW_S2.md)。

## 最终指标覆盖复核

36 个臂及控制项中 35 个覆盖规范 Same150 的 150 个任务和源簇，StyleShot 保留 149 个实际 Same 任务。可用指标臂数：DINO-C、Top-1、Bank-DINO-S 各 36；LPIPS 18；灰度 SSIM 6；Instance-DINO-S 7；有效 Instance-CSD 4（V36 同参考 S2 导出）。其中 StyleShot 的各指标分母为 149，其余为 150。Identity/重建/SG 原始 scorer 将目标 CSD 原型分数错标为 inst_csd，本轮保留源 JSON 但撤下该字段，并修复后续评分实现；未额外生成图像。127 个相对重建的配对 CI 均用精确共有 Same task IDs。

## 本次补齐实现与图表

独立 F1 修复入口 `python -m exp.paper_evidence.lpips_repair --dry-run` 已实现，严格验证原 spec、150 源/38 画家/750 任务、raw 与旧 eval。真实预检在缺少原 spec 处退出，没有构造替代集；因此仍无新的 F1 LPIPS 结果。修复执行后仅另写版本化 eval 和 provenance，旧汇总保留旧分数。报告生成器现写 runs 内的 queue snapshot，避免续跑覆盖人工审阅的 REVIEW 文档。

F1 的 CPU 同参考身份清单导出器 `exp.paper_evidence.f1_reference_contract`、F1 行级统计入口 `exp.paper_evidence.f1_statistics` 也已准备好。前者只接受原始 frozen spec、audit 与 V36 有序参考 cache，逐条校验原始 RGB/索引/hash；后者只接受明确的完整候选/基线 eval，输出 source-150、artist-38 cluster CI 与 artist-macro。2026-11-29 后续定向核查确认 V36 cache 实际位于 3060 I 盘，SHA 与 A0 manifest 相符，原先“cache 缺失”记录已撤回；原始 F1 spec/audit 字节仍未恢复；后续已在独立rebuilt_v1内生成fresh输入与9,000输出，实际阶段见页首。

### F1 上游输入恢复进展

从原有 I 盘 cache 和 F 盘冷归档定向取回 V36 `v36_eval_assets.pt`（19,756,161 B，SHA `850e214a99cc9ad34ba2e0365568825893d1f959af502db9b5aea4ae90ce8439`）和两份 `curation_manifest.json`。两份 manifest 的四个 split 在排除平台绝对路径后记录顺序及元数据完全相同，seed=20263600、created_utc 相同；artist_ood 1000 条在 I 盘均可找到原图。I/F 的任务与参考 JSON 虽字节 SHA 不同，但 150 source/750 task 行及每画派30个 reference 行逐字段完全相等。

F1 选择脚本与 Git `3df7fa01` 版本字节一致（SHA `761ff356ced1f905850c74baf4444472416132963cfcba818460191a0e1f0594`）。训练 cache 仅在远端 CPU 只读提取 4,400 个原序训练 ID，没有回传 1.4GB cache；源 cache SHA `1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2`。恢复清单位于 `runs/paper_evidence_r3/recovery/f1_original_inputs_20261129/`。这是确定性选择复现的上游证据，不能直接等同于找回旧 spec/selected records/raw；只有人数和画派计数吻合也不足以证明原150作品身份。

S1 等内容 CI、Same150 可用 C/LPIPS 与 enc20 敏感性合并于 [R3 诊断矢量图](../performance/figures/r3_evidence_diagnostics.svg)。本节与前文 Same150 SG 表沿用 S1 原合同；S2 对 SG 原输出采用与 V36 相同的 center-crop/bilinear 输入重新评分，数值见 [REVIEW_S2](REVIEW_S2.md)，两个评分合同不混用。
