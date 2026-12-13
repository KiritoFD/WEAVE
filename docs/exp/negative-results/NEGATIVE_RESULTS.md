# WEAVE 负结果、历史候选与证据边界

**更新：2026-12-13。** 本页按被检验的具体假设、数据、损失、预算和实现记录失败与未决结果。不同任务集、解码、训练种子、评测强度不能直接排名。`rejected` 表示该具体设置未进入最终闭集路线；`candidate` 表示有局部读数但不是现行模型；`incomplete` 表示证据不足以判断。这里保留研究信息和复现线索，不表示旧权重、优化器或原始运行目录仍须保留。

闭集最终路线现为 **HELIOS：E00 + P11**。当前采纳资产、配方和提交数据的唯一依据见 [最终采纳 checkpoint 与配方](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md) 及 [最终 recipe / 资产入口](../../training/README.md)。本文的 V27–V35、R4/R5/R6 记录用于解释路线选择，不把历史模型继续列作当前备选。

## V27–V35：闭集双核定型中的失败假设与边界

| 假设或候选 | 证据与结果 | 判定及边界 |
|---|---|---|
| V27 的教师对齐优于乱配目标，且 rollout 越强只增加风格 | 350-update 三臂 Cross600 Top-1 为 teacher / aligned / shuffled `36.67% / 49.00% / 50.67%`，但 ER/Uki 子集分别为 `15/240 / 2/240 / 0/240`。全局 Rollout 500/1000/1500 步 Top-1 为 `74.17% / 76.83% / 77.83%`，DINO-C 为 `.5489 / .5275 / .5197`。 | `rejected`：该小样本不支持正确配对优于乱配；长 rollout 的分类增益伴随内容分数下降。`P2_Part_Glob` 记录只到 400/1500 且没有终点评测，属 `incomplete`。不可外推到 HELIOS 配方。见 [V27–V35 考古表](../../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md)。 |
| V28 多教师逐图选优可无损蒸馏为单步学生 | 离线多专家逐图 oracle 为 `70.7%`，学生为 `40.17%`；一致的旧教师学生为 `51.33%`，V22 clean 的 one-NFE 学生为 `58.67%`。 | `rejected`：异构 oracle 的上限不能直接由学生学到；统一的监督映射更易蒸馏。此结果不证明所有多教师监督无效。近端 1/2 步的 `65.17% / 71.17%` 属推理精修，不能并作训练模型增益。 |
| V29 更长训练、增加 Pool C 或改变 P 结构会形成单调质量提升 | 3500→5000 步的 Cross600 Top-1 例子：P2b `71.17%→66.83%`、P3 `72.67%→67.17%`、P4 `75.50%→70.83%`。各臂配置与 seed 不同，报告仅支持其自身比较。 | `rejected`：更长不必然更好，不能按 loss 或训练时长推断端点质量；不能把这些组间变化解释成 Pool C 单因素因果。见 [历史实验考古](../../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) 和 [V35 证据与调参边界](../../system/final/04_EVIDENCE_AND_TUNING.md)。 |
| V30–V31 的强度解耦、EditFlow/NeutralBridge/RCSM 能替代主线 | 现有 raw/measured 汇总包含不同局部机制和结构/风格折衷，未形成可与最终闭集双核同合同比较的全面支配证据；V31 40 臂中 39 臂有测量记录。 | `rejected` 作为主线替代；具体机制只在对应报告任务中成立。没有可比证据的臂不登记为失败定理。来源与逐家族覆盖见 [实验考古表](../../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) 和规范化 [实验索引](../data/research_experiments.json)。 |
| V32 Q32 消除了所有风格与语义信息，或整个系统已摆脱所有 DINO 血缘 | 灰度 ConvNeXt + Stiefel Q32 将所测 Gram 五分类 probe 从 `91.33%` 降至 `20.67%`（随机机会 `20%`），空间布局 probe 仍为 `76.33%`。V32 22.29M P 的 Cross600 Top-1 为 `75.17%` (`s=1.00`) / `80.17%` (`s=1.50`)。E 学生更新不调用 DINO，但其 V22 clean teacher pool 的上游教师用过 DINO Q16。 | `rejected`：Q32 只消除所测二阶 Gram 通道统计，不能称“去尽风格”；Zero-DINO 仅适用于活动学生的训练/推理调用路径，不能抹去上游教师谱系。作为后续表征输入的 Q32 等必要条件资产不等于保留 V32 旧网络。见 [E/P 证据与调参](../../system/final/04_EVIDENCE_AND_TUNING.md) 与 [系统接口](../../system/final/03_SYSTEM_AND_REPRODUCTION.md)。 |
| V33 的 Q64+ 或 32×32 联合语义条件必然改善等内容前沿 | Q64+ 响应提升未达到预定显著性；32×32 联合语义让内容读数提高，但 matched-content 前沿没有收益，诊断按门槛结束。 | `rejected`：不支持把高分辨率条件注入作为当前提升方向；不代表更高分辨率条件在所有架构/数据中都无效。详见 [V33/V34 研究总结](../../system/final/04_EVIDENCE_AND_TUNING.md)。 |
| V34 的容量增长或起点校准是普遍因果律 | 特定同配方 P 从 `22.29M` 扩到 `44.54M` 后，`s=1.50` Cross600 Top-1 约 `76%→91.17%`。V35 固定 P 起点控制中，`s=.85` 的 E+A3 草稿 Top-1 `55.00%`，仅 E 草稿 `51.67%`。 | `candidate/adopted mechanism within scope`：读数支持当前 Q32 44.54M P 与 E→A3 定向起点的职责分工；不构成所有扩容都获益或 A3 在所有任务均优于 E 的定理。各自工作点、交叉条件和配对边界见 [V35 证据](../../system/final/04_EVIDENCE_AND_TUNING.md)。 |
| 早期 V35 C2/P00 是现行均衡与深重绘的统一最终 P | V35 原系统审计确立 E-only 高内容出口与 `E→A3→P→S10B` 重绘出口。随后 P11 训练和独立调度选择以新的配置、权重和评测登记；论文最终采纳 P11，并用 K1+2B/I09，P00 保留作测速/消融参照。 | `rejected as current identity`：历史 C2/P00 指标仍是其协议下的实测，不可改写为 P11；也不可继续称 P00 是最终深重绘模型。当前权重身份、指标和全部范围以 [最终采纳配方](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md) 为准。 |
| 一个统一模型或单一强度能代表高内容编辑与强风格重绘 | V35 E-only `λ=.75` 为 Cross600 DINO-C `.7204`、Top-1 `45.33%`；`E→A3→P` 在 `s=1.50` 为 DINO-C `.3435`、Top-1 `91.17%`。 | `rejected`：分类率和内容分数沿强度移动；保留高内容 E 出口与重绘出口是职责分离，不可拿最高 Top-1 宣称所有质量维度更佳。以上是历史 V35 点，非 P11 最终数值。见 [V35 系统与证据](../../system/final/04_EVIDENCE_AND_TUNING.md)。 |

## R4、R5 与 R6：候选变体、推理和训练动力学

| 假设或候选 | 证据与结果 | 判定及边界 |
|---|---|---|
| R4.1 的 recipe continuation 全谱优于冻结基线 | 队列 `COMPLETE_WITH_GAPS`：78 项含 9 reused、62 done、4 optional unimplemented、3 failed；339 份 full750 逐任务 JSON 完成核对。E+P 续训组合在 `s=1.50` Top-1 为 `87.00%`，冻结原版为 `91.00%`；高内容端有 DINO-C/LPIPS 局部改善，但其它轴付出代价。 | `rejected` 为整体替换；局部变体不是全前沿胜出。failed/unimplemented 是队列状态，不自动等于科学失败。见 [R4.1 完整报告](../../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)。 |
| R5 Scratch 的单个 LR/β 调整能全强度支配原配方 | 固定 EMA `.996` 的单 seed scratch 对照中，E01 在 `λ=1.00` Top-1 `+4.17pp`、LPIPS `−.0033`，低强度不保有同向增益；E02 在 `λ=.75` Top-1 `+4.83pp`，同时 DINO-C `−.0131`、LPIPS `+.0160`。P04 的 `.5×` LR 在 `s=1.50` Top-1 `+12pp`，同时 DINO-C `−.0222`、LPIPS `+.0075`；P05 高 LR 高强度没有可靠增益。 | `candidate`：保留特定强度的研究观察，不替代最终 E00/P11；source-cluster CI 不估计训练 seed 方差，Test750 已用于候选选择。R5 Scratch 与 R5-WikiArt 域适配是不同研究族，不能混名或合并结论。见 [R5 Scratch 分析](../../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)。 |
| R6 纯 latent E 足以取代 RGB 项，或某个 latent loss 可独立归因 | 四臂 E-only 在 `λ=.75` 的 Cross600 Top-1 为 `26.25%–28.83%`，错目标为 `2.50%–3.67%`；固定 V35 P 接 latent E 草稿后为 `42.75%–45.83%`。Haar 从 `.20→.40` 在该强度 Top-1 `+2.00pp`，DINO-C `−.02279`、LPIPS `+.02616`。 | `rejected`：该 latent 配方有目标响应但性能有限；它没有做 RGB moments/GSS/GAN 的匹配 leave-one-out，不能据此判这些 RGB 损失可删除，也不能把 E→P 增益归因于某个 latent 损失。详见 [3060 R6 结果](../../system/optimization/3060_R6_LATENT_RESULTS.md)。 |
| 固定 V35 checkpoint 可直接将发布推理从六步降为四步 | 四步在 6 个强度中 5 个通过预先设定的 Cross/Same/感知非劣门；`1.25` 档 Same150 CI 下界未过门，五步补测通过。 | `candidate`：缩短推理在已测 checkpoint/强度可行，但发布默认仍是六步；不可把五个点的通过说成全谱通过，三步未测。见 [R6 配对评测](../../system/optimization/3060_R6_LATENT_RESULTS.md)。 |
| 训练越久越好，或单轨迹内部量可给在线早停 | R6.1 完成 18 臂、56,700 updates 和 144 个 Test750 端点评测，均为 seed42。P2500 相对 P111 在 `s=1.00` Top-1 `+6pp`、Q `−.04499`；P5000 的 Q/Top-1 更低且 LPIPS `.60383` 高于 P111 `.59182`。密集 P111 的已测子集在不同步数分别出现 Q/Top-1 峰；step2200 未形成完整评测。R6.3 为计划；后续早停信号分析未找到有独立 seed 预测增量的策略。 | `rejected`：“越长越好”；`incomplete/rejected for deployment`：自动早停无可启用证据。2800 是一条不完整轨迹的回顾性 observed-subset 点，不是在线停止器。仅 seed42、源图 cluster bootstrap 不含 seed 方差。见 [R6.1 结果](../../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[12 月早停分析](../../performance/EARLY_STOP_INTERNAL_SIGNALS_20261212.md) 和 [早停计划](../../archive/historical/experiments/r6_3/CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md)。 |
| R6.1 GAN-only / 延长 E 单调提升整体质量 | λ=.75，E001 GAN-only 的 Q=`6.41424` 高于 E111=`6.40166`，Top-1 却为 `39.67%` 对 `43.33%`；更长 E 训练可提高 Top-1，但不稳定提高 Q。 | `rejected`：一个质量轴不能代表复合质量，E loss 开关效应不能线性相加；该矩阵 Patch-SWD-off 且单 seed，不是最终 E00 训练合同。 |
| P11 的新训练与 I09 推理设置只是历史候选 | 200-task 搜索中 I09 `(λ=.90, τ0=.67, w_mul=1.20, late_boost=0)` 的 BSS `.6476`，I10 `.6469`；扩至最终登记 All750，P11+I09、K1+2B `s=.90` BSS `.6734` / Top-1 `84.00%`，`s=1.25` Top-1 `92.40%`；Holdout-750 `s=.90` BSS `.6791`。 | `adopted`：12 月候选筛选后，最终明确选 P11+I09。200-task 搜索分只属筛选，不代替最终 All750/Holdout；`s=1.25` 的更高分类率伴随 DINO-C `.4045`、LPIPS `.6544`，不是全指标胜出。P11 历史输出和 P00/C2 不得互相覆盖身份。见 [I09 筛选](../../performance/P4_P11_INFER_SEARCH_20261212.md)、[P11 最终曲线和 Holdout](../../performance/P4_8H_FINAL_REPORT_20261212.md)、[采纳数值](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)。 |
| 一个短期 Round-4 champion 等于最终 P11 主线 | 8h 报告中 P15 是该阶段的 200-task champion，并有 All750/部分 Holdout 曲线；P15-newSched 在 `s=.90` BSS `.6700`，P11-newSched `.6725`，最终选定的 P11/I09 使用不同的独立推理合同与 All750 主指标。 | `rejected`：不同训练 arm、推理 schedule 和 selection stage 不能因文档里的 “Champion” 合并为全局冠军。最终身份只由采纳记录确定。见 [Round-4 报告](../../performance/P4_8H_FINAL_REPORT_20261212.md) 与 [最终采纳配方](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)。 |

## 不得泛化的说法

- “Q32 消除了全部风格信息”应限定为“在所测 Gram probe 上接近随机水平”；空间布局 probe 仍保留可预测性。
- “Zero-DINO 表示整个教师和数据血缘从未使用 DINO”忽略了 V22 teacher 的祖先条件；只描述活动学生路径。
- “V30–V35 旧 checkpoint 有数值，所以仍有多个现役模型”混淆历史证据和当前资产。历史分数、配置及必要源代码可保留作知识；模型身份与当前资产清单见最终配方和资产 manifest。
- “P00 是最终深重绘模型”不符合 2026-12-13 的采纳记录；P00 是计时和消融参照，深重绘采用 P11+I09、K1+2B。
- “最高 Top-1 即最佳质量”忽略 DINO-C、DINO-S、LPIPS、Same150、BSS 和人类感知之间的取舍；按各自注册协议报告全部相关轴。
- “训练越久越好”“EMA 是独立训练 seed”“事后 oracle 证明在线早停”均不成立。
- `R5 Scratch` 与 `R5-WikiArt`、R6 latent 消融与 R6.1 RGB/SWD-off 矩阵、V21 DINO-Q32 与 V32 ConvNeXt-Q32 都是不同实验身份，不合并指标。

历史路线证据、规范化实验/run/eval/source 索引与覆盖缺口见 [实验详细台账](../EXPERIMENT_LEDGER.md) 和 [机器索引](../data/research_experiments.json)。训练权重、cache 与日志的退休状态由本轮 closure 收据记录；本负结果页只保留可复核的科学结论和来源路径。

## V4–V21：更早路线的边界（保留原有负结果）

| 假设或路线 | 结果 | 得到的认识 | 判定及证据边界 |
|---|---|---|---|
| 空间高频残差比子带聚合更能传递目标笔触 | 空间 HF 路线历史 DINO-S `.4901`，但 DINO-C `.4043`、LPIPS `.5382`；子带版本 DINO-S `.4886`、DINO-C `.7981`、LPIPS `.2966`。 | 局部高频匹配可以利用源图结构形成捷径，单看风格分数会掩盖结构坍塌。 | 具体架构 `rejected`；指标属于旧历史口径。[证据](../../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 拼贴伪 GT 直接提供强风格训练目标，或 V5 Oracle 统计可由逐图 latent 优化达到 | V4 S1 Cross600 为 DINO-S `.3747`、DINO-C `.8621`、LPIPS `.2515`，只通过原四项门中的 LPIPS；A_P5 可达目标保留率约 `53.8%`。V5 多臂 ΔT 大多在 `±.01`，目标统计提升时源统计常明显损失；Route C 双种子未过完整质量门。 | 伪标签强度不等于学生可达增益；特定 oracle 约束可限制蒸馏上限，但换 Oracle 定义可能改变结论。 | 具体 V4 S1 和该 V5 目标 `rejected`；不是 latent 不可表达定理。未执行的 V4 后继不算失败。[证据](../../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 直接叠加 DINO 风格分类梯度、近邻检索目标或蒸馏即给出正确编辑方向 | R1 Oracle 可提高 Cross600 目标 Top-1，但损耗内容保持；Q2a 学生蒸馏后仍低于教师。旧 R2 bootstrap 使用 `np.isin` 抽簇，重复抽中的 source cluster 被折叠，均值不变但相关 CI 不可靠。 | 分类边际不等于受内容约束的生成方向，检索目标不等于分布梯度；统计实现错误不能作为机制反证。 | 指定残差/检索配置 `rejected`；R2 细小差异显著性结论 `incomplete`，粗均值与差距门仍可报告。[证据](../../archive/historical/early-research/1111/weave/04_r1_oracle_distill_r2.md) |
| V7–V9 的分布蒸馏、桥接或双域小样本证明五风格生成 | Pure RDMD 曾内容崩塌，Stable 变体 Top-1 约 `0.8%–2.3%`；V8 Content-OT Test600 Top-1 约 `2.7%`，Same150 是硬旁路。V9 仅 Imp↔Ukiyo-e 的 60 个有序任务，OT `.5` 在 4,000 步 Top-1 `31.67%`，到 8,000 步降至 `10%`。 | 不稳定梯度会崩塌，强保守约束趋于无操作；OT 改善连续统计不等于目标识别。 | 指定设置 `rejected`；双域结果 `incomplete`，不可外推五类 Test600。[证据](../../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md) |
| V10/V11 结果否定全部分布监督 | V10 存在损失非零而梯度为零及混合目标分组问题；修正后的 V11 四臂在 Quick200 仍未得整体收益，learned SWD 梯度比 `.0249`、fixed raw latent `.8020`。 | 错梯度实现不能形成机制反证；修正后局部对照也不能覆盖所有监督空间。CSD 空间路线没有正式可核结果。 | V10 原臂机制结论无效；V11 指定设置 `rejected`；未验证路线不判负。[证据](../../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md) |
| V10.1 近邻检索目标等于正确风格更新方向，V10.2 恢复对齐等于画派特异 | 恢复方向余弦按 q 的 Top-1/Top-8/软匹配为 `−.2535/−.3023/−.5244`，按 v 匹配约 `−.04`，KDE 为 `+.3022`。混合画派 KDE 得到目标 KDE 代理对齐的 `95%`，估计特异分量约 `5%`；去 v 权重均值臂的混合对照特异性仅 `0.9%`。 | `rejected`：供体检索与密度梯度方向不同；latent 统计恢复代理主要读到通用纹理恢复。不能由此否定其他特征空间或监督目标。[V10.1/V10.2 结果](../../archive/README.md)。 |
| V12 内容 Query 闸门或 V13 局部 DWT token 可提供主导画派生成方向 | V12 五臂 Top-1 比 LD4 低约 `1–2pp`，风格方向与 Query 梯度余弦约 `.09–.15`，闸门没有 binding。V13 DWT token painting accuracy `.425`、margin `−.0028`。 | `rejected`：所测 Query 闸门及局部 DWT token 未成为现役前沿突破点；不推广到其他空间或长程表示。[历史 V12/V13 汇总](../../archive/README.md)。 |
| V14 的局部频带表征比长程空间语义更适合作画派条件 | DINO patch 224px 的 painting accuracy `.793`、margin `.258`；DWT 64px patch accuracy `.544`。 | `rejected`：该 probe 支持长程空间布局含有更强判别信息；不单独证明 DINO 特征适合作为最终生成条件。[历史 V14 汇总](../../archive/README.md)。 |
| V15–V17 自配对 Flow 扩容、CFG 或频带残差足以消除高噪声源锁 | V15 宽度 96→384、容量 `.13M→34.2M` 后纯噪端 Top-1 达 `49.3%`，但 τ₀=.7 编辑为 `6.67%`，源类预测约 `59%`。V16 训练集中 `57.8%` Impressionism 造成 ER/Ukiyo-e 先验坍缩为 `0%`。V17 的 P2_S4（12k 步、DINO patch 上下文、`u_tgt−u_src` 无压缩差分）达 `13.33%`，高于 B_teacher 的 `11.83%`，但仍有限。 | `rejected`：自配对容量不是跨风格映射，τ₀=.7 源锁仍主导；特定 V17 配方改善不构成通用上限。后续需要区分教师标签目标和生成起点。[历史 V15–V17 汇总](../../archive/README.md)。 |
| V15–V18 扩大自配对生成模型即可解决跨风格源锁 | 34.2M 路线在自配对 τ₀=0 达 `49.3%`，但 τ₀=.7 编辑由 `10.67%` 降至 `6.67%`；V18 自配对控制约 `18.67%`。 | 学会重建或生成不等于忘掉源风格完成跨域编辑。 | 自配对目标下的编辑假设 `rejected`；不外推到所有单步模型。[证据](../../performance/MASTER_LEDGER.md) 与 [V15–V18 阶段考古](../../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) |
| Q32 去除了所有源风格和语义，或 SWD 可完全删去 | 所测 Gram probe 约 `20%` 随机水平，空间布局 probe 仍约 `76.33%`。一个 SWD-off seed 在 s=1.50 Top-1 `−1.50pp`、DINO-S `−.0038`（CI 跨零），内容与 LPIPS 改善。 | Q32 只约束所测二阶统计；SWD-off 显示强度相关折衷，图像 bootstrap 不覆盖训练 seed 差异。 | “完全去风格”和“SWD 全面等效”均 `rejected/incomplete`；SWD-off 不是独立 seed 结论。[Q32证据](../../system/final/01_E_CORE.md) 与 [SWD 消融](../../performance/swd_ablation/README.md) |
| V19–V21 的高风格分数证明开放参考全指标支配 | V19 PRISM-1 Cross600 Top-1 `44.33%`；V20 Coarse-16 D1 Top-1 `64.00%`。V21 单参考 DINO-S `.6006`，同时 DINO-C `.3970`，低于 StyleGallery 的 `.6113`。 | 正交分解、单步编辑及 Coarse-16 布局提供后续研究前身；闭集原型、任意单参考和内容保持是不同问题。 | 不构成开放参考双轴全面支配，不能与 HELIOS 闭集合并排名。详见 [历史 MASTER_LEDGER](../../performance/MASTER_LEDGER.md) 和 [历史实验总账](../EXPERIMENT_LEDGER.md)。 |

## 未执行不等于失败

以下路线只能标为 `incomplete`：V4 S3/S4a、V5 Direct/ODE 摊销分支、V6 若干后续臂、V10 exp13/36、V11 d3/d4，以及被早期 gate 跳过的 encoder 或联合训练阶段。代码、配置、冒烟或计划书都不能代替完整训练和目标协议评测。详见[早期考古未执行路线](../../archive/historical/early-research/1111/weave/05_archaeology_and_unexecuted_routes.md)。

## V36/V37 One-shot、加速部署的替换边界

- V37 的指定 Reference E 续训在更长训练后仍偏保源；等内容 Artist/Movement holdout 的风格及 2-way 配对差多为负，并有教师捷径混杂。两个已测配置未达到替代 V36 P+A3 的门槛；这不否定所有开放域参考方法。[V37结果](../../one-shot/V37_RESULTS.md)。
- Fast-5 有一档 Same150 非劣门失败；全谱 CFG 学生在 s=1 / 1.5 的 Top-1 分别下降约 `3.17pp / 7.83pp`。速度收益必须逐强度检查质量门；encoder 重建 MAE 不能单独预测下游效果。[部署与蒸馏结果](../../system/OVERALL_REPORT.md)。
- fresh F1 Artist-Holdout 使用新冻结评测合同，不能回填为历史合同复现。F1 final 报告标记新协议 complete 且 `missing_gates=[]`；LPIPS reference 归一化问题修正前，不用其 LPIPS 主张内容结论。[S1审查](../../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md) 与 [F1 final JSON](../../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json)。
