# V0–V26 历史知识与运行资产退役索引

本页把早期版本整理成可检索的研究结论和分组处置依据。当前生产路线为 HELIOS E00+P11；V0–V26 的模型权重、optimizer、EMA/训练轨迹、旧 latent/cache/raw 与生成图库均属于已完成路线的运行资产。完成结论、配置/命令、指标和来源记录提炼，并逐项排除现行依赖后，按下表执行 `DELETE_RETIRED_AFTER_DISTILL`。唯一副本、`best`/`final` 命名和可再次训练都不改变处置状态。

保留的是原始数据、必要裁判输入、仍被当前训练/推理/评测读取的最小固定张量，以及代码/配置/历史数值。缓存目录名含 V18、V20、V22、V26 并不足以判定其内容已退休；先核对消费者，再把现行必要张量迁到 canonical 路径。此索引不声称原始旧 run 包或每个 checkpoint 已在当前 checkout 复核，也不代替远端逐组清理收据。

## 研究结论与证据等级

同一行内数字只在该行指出的历史协议下解释。旧 750、Cross600、Quick200、双域 60 任务和不同 VAE/decoder 不能直接横向排序。当前机器索引把专题、run、checkpoint、EMA 和工作点评估分开，引用数量不是训练 run 数。

| 历史族 | 留下的研究结论 | 复现/证据等级及来源 |
|---|---|---|
| 早期基线、V0–V3 与 V4–V5 | 旧模型新训 epoch 6 的历史 750 指标为 DINO-S .4867、DINO-C .8280。空间高频路线上 DINO-S .4901 同时出现 DINO-C .4043、LPIPS .5382；子带残差为 .4886/.7981/.2966。V4 S1 拼贴伪 GT 的 Cross600 为 DINO-S .3747、DINO-C .8621、LPIPS .2515，目标可达率受限。V5 latent Oracle 多数 ΔT 在 ±.01；Route C 双 seed Cross600 的 ΔT +.02890、DINO-S .41624、DINO-C .80933、LPIPS .22004，未过挑战和内容门。 | W01–W07 是当前保留的报告级摘要；不少原始配置、源码快照、逐任务记录和权重未随 checkout 分发。见[早期模型至 V5](1111/weave/01_early_model_and_v4_v5.md)、[负结果台账](../../../exp/negative-results/NEGATIVE_RESULTS.md)及[复现等级总账](../../../exp/EXPERIMENT_LEDGER.md)。 |
| V6：真实自配对、Direct、Score Difference、R1/R2 | D1 双 seed ΔT +.02969；α=.70 后 ΔT +.02139、DINO-C .8777、LPIPS .2507。Score Difference 强/均衡两点分别为 ΔT +.03370/.02952、DINO-C .8469/.8616。其后 23 臂历史 Val200 矩阵中，小模型 L11 为 217,824 参数、较 1,881,792 少 88.4%，ΔT +.0421、Top-1 .030，风格识别仍低。R1/R2 显示更强分类方向会损失内容；R2 的 cluster bootstrap 折叠重复抽中簇，点均值可读，相关 CI 不作为已验证显著性。 | V6 指标按原报告协议保留；原始主要来源曾在 `docs/v6/`、`tools/v6_next/`，当前摘要见[V6 Direct/ScoreDiff](1111/weave/02_v6_direct_scorediff_ablation.md)、[R1/R2](1111/weave/04_r1_oracle_distill_r2.md)、[负结果](../../../exp/negative-results/NEGATIVE_RESULTS.md)。逐臂配置与 resume 闭包不完整。 |
| V7–V9：Tweedie、DMD、Content-OT、双域桥 | V7 Pure DMD 曾崩塌至 DINO-C .0804、LPIPS .845；Stable 变体 Top-1 仅 .8–2.3%，呈近似无操作。V8 Content-OT 的 Test600 Top-1 约 2.7%，Same150 为求解器硬旁路。V9 只测 Impressionism↔Ukiyo-e 共 60 个有序任务，OT .5 在 4000 步 Top-1 31.67%，8000 步降为 10%，不能外推五风格。 | 报告级汇总可追溯；部分运行实现修正前后必须分开。见[V7–V11 分布路线](1111/weave/03_v7_to_v11_distribution_routes.md)和[负结果](../../../exp/negative-results/NEGATIVE_RESULTS.md)。 |
| V10–V11：密度检索、SWD、在线桥、EDM | V10 五域 suite 38/40 可实现，exp13/36 未实现；不能称完整 40 臂比较。04L/04M 混合 batch 将 Quick200 Top-1 .11 提至 .13，仍未解决困难目标。早期 V10 有损失非零而梯度为零；不能把它作为 SWD 机制失败证据。修复后的 V11 四臂 Quick200 无整体收益，learned SWD 梯度比 .0249、fixed raw latent .8020，结论仅适用于对应监督空间和预算。 | 部分报告为二级摘要；计划臂、实现臂、训练臂、完整评测臂分开。见[V7–V11 分布路线](1111/weave/03_v7_to_v11_distribution_routes.md)、[未执行与修正记录](1111/weave/05_archaeology_and_unexecuted_routes.md)及[负结果](../../../exp/negative-results/NEGATIVE_RESULTS.md)。 |
| V12–V14：检索/恢复、判别梯度、DWT 与语义表征 | 内容条件检索向量不是目标分布梯度，报告方向余弦约 −.25 至 −.53；KDE 恢复收益约 95% 为通用“像画”先验，约 5% 画派特异；局部 DWT token 的历史风格分类约 .544，224px DINOv2 patch 约 .793。结论是限定机制和报告协议，不推导所有检索或小波监督无效。 | 当前保留的数值主要来自二级汇总，原 V12–V14 主报告不在本 checkout。见[历史总性能账本](../../../performance/MASTER_LEDGER.md)、[V0–V26 实验考古](../operations/1130clean/01_WEAVE_experiment_archaeology.md)和[负结果](../../../exp/negative-results/NEGATIVE_RESULTS.md)。 |
| V15–V18：自配对流、扩容、源风格锁定 | 34.2M 自配对模型在 τ₀=0 生成 Top-1 49.3%，τ₀=.7 编辑仅 6.67%；V17 P2_S4 报告点为 13.33%，协议和匹配对照不全；V18 B2 CCF τ₀=0 为 18.67%。V16 教师相对基线的 Cross600 Top-1 +.01167、DINO-S +.00641，同时 DINO-C −.01275、LPIPS +.01240，属单权重评测中的风格/内容取舍。 | `research_experiments.json` 收录报告级摘要与映射到的若干当前 run/eval 路径，但原 V15–V18 主报告、训练 seed 和 checkpoint/EMA lineage 不完整。见[规范化机器实验索引](../../../exp/data/research_experiments.json)的 `EARLY.V15-V18_SOURCE_LOCK`、[考古记录](../operations/1130clean/01_WEAVE_experiment_archaeology.md)和[历史总账](../../../performance/MASTER_LEDGER.md)。 |
| V19–V21：PRISM、Core-SLF、单参考与 Stiefel Q32 | V19 PRISM-1 的 Cross600 Top-1 44.33%、DINO-C .7440；V20 D1 Core-SLF 为 Top-1 64.00%、DINO-S .5789、DINO-C .5005；V21 精确单参考 Top-1 52.83%、DINO-S .6006，但 DINO-C .3970，低于 StyleGallery .6113。Q32 将特定 Gram probe 从 92.33% 降至 20% 随机线，只能说明所测二阶泄漏，不代表空间布局或全部风格信息消失。V21 DINO 条件与后来的当前 Q32 是不同资产血缘。 | `MASTER_LEDGER.md` 含早期宣传性标题，使用其顶部勘误和内容—风格边界；更正后的研究结论见[负结果](../../../exp/negative-results/NEGATIVE_RESULTS.md)、[当前机器索引](../../../exp/data/research_experiments.json)及[V0–V26 考古](../operations/1130clean/01_WEAVE_experiment_archaeology.md)。V19–V21 运行二进制为退役对象，当前必要原料另按消费者核验。 |
| V22–V26：固定权重 K 矩阵、参考/内容约束、EditFlow 与 teacher lineage | 现有考古摘要记录 V22 T4S Top-1 在 step1200/1500 为 73.67%，step3600 为 65.67%；不同臂不得按同名合并。V22 K1/K4/K8 的历史固定权重干预支持当时 K 多模态 bank 优于类均值/合并 bank，但不能外推为当前权重的普适 K8 优势。V23–V25 改进内容锚点、真参考和 teacher 配方；V26 早期 F2 的 11% 来自教师方向反置，按无效记录处理。 | V22 原始 run、seed、task count 和 JSON 未恢复；V23–V26 主要依赖考古摘要和少数 V25 机器审计文件。见[V0–V26 考古](../operations/1130clean/01_WEAVE_experiment_archaeology.md)、[机器实验索引](../../../exp/data/research_experiments.json)的 `V22_FIXED_WEIGHT_K1_K4_K8` 及 `docs/archive/historical/versions/v25/` 的审计数据。其余 primary report/checkpoint 不在当前 checkout，标为 `HISTORICAL_PARTIAL`。 |

## 二进制退役分组

下表为资产价值层面的默认处置，不要求旧二进制另有备份。执行端必须将候选映射到具体现存路径、run/arm 和大小，排除活动任务、源数据、投稿、共享缓存及已迁出的当前依赖，再做有收据的分组删除。没有原始 run ID 的早期资产须用已有 metadata/日志限定归属；不以目录前缀直接删除，也不以“unique”转成永久 HOLD。

| 退休组 | 覆盖路线 | 可退役大件 | 提炼后长期保留 | 明确排除/边界 |
|---|---|---|---|---|
| `RETIRE_V00_V05` | 早期基线、V0–V3、V4–V5 | 旧模型 checkpoint、optimizer、EMA、短程 resume、拼贴/latent/生成缓存、重复图库 | W01–W07 摘要、实际存在的配方和代码指针、评测表与任务定义 | 共享原画与最终评测源图继续保留；V4 S3/S4a、V5 Direct/ODE 未运行者不写成实验失败。 |
| `RETIRE_V06` | D1、F1、ScoreDiff、减法矩阵、R1/R2 | 历史训练/optimizer/EMA、探针权重、逐批 latent/raw | 23 臂核心结果、R1/R2 指标和 bootstrap 实现缺陷说明 | 任务定义、裁判输入如被正式评测复用，归现行评测白名单，不随模型退休。 |
| `RETIRE_V07_V11` | Tweedie/DMD、Content-OT、双域桥、V10/V11 | 旧生成器、score/critic 权重与 optimizer、训练/推理 cache、原始图片堆 | 实测结果、符号/梯度修复边界、实施/评测覆盖、任务规模 | V10 未执行/未实现项为 `incomplete`；不能作为“失败 arm”或删掉能说明缺项的代码记录。 |
| `RETIRE_V12_V14` | KDE/检索、DWT、语义探针 | 检索索引二进制、旧特征/cache、探针 checkpoint 和 optimizer | 机制数值、被否定的宽泛说法和来源缺口 | 当前共享裁判模型及原始训练数据受保护。 |
| `RETIRE_V15_V18` | 自配对 FM、容量/结构对照、双流诊断 | 全部旧模型/优化器/EMA 轨迹、V15–V18 per-arm raw latent 与大图集 | 16 配置身份/成本口径、V16/17/18 已报告指标、V18 源风格锁定结论 | 研究索引已映射的 measured JSON 若体积小并承载唯一逐任务数值，先检查是否已被规范化数据覆盖；仅保留规范化数值文件，不保留模型权重。 |
| `RETIRE_V19_V21` | PRISM-1、Core-SLF、1-shot、V21 Stiefel | 旧网络 checkpoint/resume、optimizer/EMA、训练/特征批缓存、生成 raw | Cross600 指标、任务/协议边界、Q32 probe 和模型区别 | 当前 E/P、当前 Q32/K8/A3 最小张量若有实际消费者，提取后迁至 canonical；不得把 V21 DINO Q32 当作当前输入。 |
| `RETIRE_V22_V26` | T4S/持续时间曲线、K 矩阵、参考值/teacher/学生/编辑流 | 非现役 teacher/student 权重与轨迹、reference embedding 大缓存、逐任务生成图/latent | step 曲线、K 矩阵结果、teacher 方向更正、V25 strength 曲线审计 JSON 与论文必需小图 | V25 strength 曲线目前有源码相对路径消费者；迁移或改正该路径前保护[审计 JSON](../versions/v25/audits/a04_strength_curves.json)。V22 K 结果不是当前 K8 依赖证明。 |

**复现级别约定：** 历史数字仍能从已有逐任务数据按原协议重算时标 `RECOMPUTE_FROM_RETAINED_DATA`；只有表格/summary 时标 `REPORTED_SUMMARY_ONLY`；关键身份、数据或原始值缺失时标 `HISTORICAL_PARTIAL`；未执行/被取消标 `NOT_RUN`。只有现行胜出路线进入训练/推理闭包。旧路线今后如需复现，应基于公开代码/原始数据重新立项，不能声称凭保留摘要可精确续训。

## 来源导航

- [早期 V4/V5 与伪 GT](1111/weave/01_early_model_and_v4_v5.md)
- [V6 Direct、ScoreDiff 和减法实验](1111/weave/02_v6_direct_scorediff_ablation.md)
- [V7–V11 分布路线](1111/weave/03_v7_to_v11_distribution_routes.md)
- [R1/R2 Oracle 与蒸馏](1111/weave/04_r1_oracle_distill_r2.md)
- [未执行项与更早考古](1111/weave/05_archaeology_and_unexecuted_routes.md)
- [V0–V26 考古与旧资产处置记录](../operations/1130clean/01_WEAVE_experiment_archaeology.md)
- [规范化机器实验索引](../../../exp/data/research_experiments.json)、[实验台账](../../../exp/EXPERIMENT_LEDGER.md)、[负结果台账](../../../exp/negative-results/NEGATIVE_RESULTS.md)
- [历史性能汇总](../../../performance/MASTER_LEDGER.md)，按文首勘误和本页比较边界使用
