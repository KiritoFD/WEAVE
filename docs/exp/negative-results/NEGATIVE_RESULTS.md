# CLEAVE / WEAVE 负结果与边界

“失败”绑定到被测试的假设、数据、损失、预算和实现。表中的数值来自各自阶段报告，任务集不同的行不能直接排名。`rejected` 表示这个具体设置未过门，`incomplete` 表示证据尚不能作成败判决。

| 假设或路线 | 结果 | 得到的认识 | 判定及证据边界 |
|---|---|---|---|
| 空间高频残差比子带聚合更能传递目标笔触 | 空间 HF 路线历史 DINO-S .4901，但 DINO-C .4043、LPIPS .5382；子带版本 DINO-S .4886、DINO-C .7981、LPIPS .2966 | 局部高频匹配可借助源图结构形成捷径，单看风格分数会掩盖结构坍塌 | 具体架构 rejected；指标属于旧历史口径。[证据](../../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 拼贴伪 GT 直接提供强风格训练目标 | V4 S1 Cross600 DINO-S .3747、DINO-C .8621、LPIPS .2515，只通过原四项门中的 LPIPS；A_P5 可达目标保留率约53.8% | 伪标签拼贴强度不等于学生可达增益，LL 混入、覆盖裁剪及频带可达性都需先测 | S1 rejected；尚未执行的 V4 后继不计失败。[证据](../../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 该 V5 Oracle 目标能由逐图 latent 优化达到 | 多臂 ΔT 大多在 ±.01，提升目标统计时源统计也常明显损失；Route C 双种子未过完整质量门 | 特定目标和约束下的可达性不足会让后续蒸馏没有更高上限，但换 Oracle 定义可改变结论 | 该目标 rejected，不是 latent 不可表达定理。[证据](../../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| DINO 风格分类梯度直接叠加即可指导编辑 | R1 Oracle 在 Cross600 提高目标 Top-1，但消耗内容保持；Q2a 学生蒸馏后仍低于教师 | 分类边际不等于内容受约束的生成方向，强度与方向需另行限制 | 特定直接残差/蒸馏配置 rejected。[证据](../../archive/historical/early-research/1111/weave/04_r1_oracle_distill_r2.md) |
| 旧 R2 的小幅蒸馏差异已被 cluster bootstrap 证实 | 复审发现 R2 统计 helper 用 `np.isin` 抽取 cluster，重复抽中簇被折叠；均值读数不因此改变，但相关 CI 不可靠 | 统计实现错误不能被当作无效机制证据，微小效应的置信结论需重算 | CI 的显著性结论 incomplete；粗粒度均值与差距门仍可报告。[证据](../../archive/historical/early-research/1111/weave/04_r1_oracle_distill_r2.md) |
| V7–V8 的单步分布蒸馏及多步桥能在现有设置下获得强风格且保内容 | Pure RDMD 曾内容崩塌，Stable 变体 Top-1 约0.8–2.3%；V8 Content-OT 的 Test600 Top-1 约2.7%，Same150 为硬旁路 | 不稳定梯度会崩塌，强保守约束会趋于无操作；OT 改善部分连续统计不等于目标识别 | 指定设置 rejected。V7 DMD 符号修复后结果需与修复前分开。[证据](../../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md) |
| V9 双域小样本成功证明五风格生成 | V9 仅覆盖 Imp↔Ukiyo-e 的60个有序任务；OT .5 在4000步 Top-1 31.67%，至8000步降至10% | 任务域和训练步数影响明显，60任务双域数值不能外推五类 test600 | 全域结论 incomplete。[证据](../../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md) |
| V10/V11 的所有 SWD 试验都已否定分布监督 | V10 存在损失值非零而梯度为零，以及混合目标分组；修正后的 V11 四臂在 Quick200 仍未带来整体收益，但 learned SWD 梯度比仅 .0249，fixed raw latent 为 .8020 | 错梯度实现不构成机制反证；修复后的局部对照也不足以概括所有分布监督空间 | V10 原臂机制结论不成立；V11 指定设置 rejected。CSD 空间路线没有正式可核结果。[证据](../../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md) |
| 更大自配对网络即可改善跨风格编辑 | 34.2M 路线在自配对 τ₀=0 达49.3%，但 τ₀=.7 编辑仅6.67%；V18 自配对控制约18.67% | 学会重建/生成不代表能忘掉源风格并完成跨域编辑 | 自配对目标下的编辑假设 rejected。[证据](../../performance/MASTER_LEDGER.md)、[阶段考古](../../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) |
| Q32 去除了所有源风格与语义信息 | 所测 Gram probe 约20%随机水平，但空间布局 probe 约76.33% | 正交约束消除的是所测二阶通道协方差泄漏，仍保留内容布局语义 | “完全去风格”表述 rejected；二阶 Gram 结论保留。[证据](../../system/final/01_E_CORE.md) |
| P-Core SWD 可无条件删除且完全等效 | 一个 seed 的 SWD-off 曲线多数强度相近，s=1.50 Top-1 −1.50pp、DINO-S −.0038（CI跨零），内容和 LPIPS 改善 | 结果与取舍随强度变化；配对任务 bootstrap 不覆盖训练种子差异 | 全面等效 incomplete；SWD-off candidate。[证据](../../performance/swd_ablation/README.md) |
| R6.1 GAN-only E 同时提高质量和目标识别 | λ=.75 时 E001 Q=6.41424 vs E111 6.40166，但 Top-1 39.67% vs 43.33% | 综合分与目标分类会给出不同偏好，损失效果不能从单一指标概括 | 指定纯 GAN 配方未支配完整配方。[证据](../../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| R6.1 更长 P 训练必然提高质量 | P2500 的 s=1 Top-1 比 P111 高6pp、Q 低约.045；P5000 在 s=1 的 Q/Top-1 更低，LPIPS .60383 高于 P111 的.59182（更差）；密集曲线不同指标峰值不一致 | 独立训练周期与 trajectory endpoint 不能混成同一单调趋势 | “越长越好” rejected；稳定早停规则 incomplete。[证据](../../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| 单轨迹内部 RMS 已可用作在线早停器 | 单轨迹、缺失 step、CPU probe 协议不一致；旧 gate 来自不同网络头和损失分解 | 内部量随训练变化不证明其在 step/LR 之外能预测质量，也不证明净节省成本 | 自动 stop 不采用。R6.3 文件为设计计划，没有执行结果。[证据](../../performance/data/r6_1_early_stop_analysis_20261203.json)、[R6.3 计划](../../archive/historical/experiments/r6_3/CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md) |
| One-shot Reference E 续训必然取代 P+A3 | V37 E1 更长训练后仍偏保源；等内容 Artist/Movement holdout 的风格/2-way 配对差多为负，另有教师捷径混杂 | 反向代理配对的教师信号弱，可能教成保守修复，不是通用长训上限 | V37 两个指定路线 rejected；V36 P+A3 仍为正式基线。[证据](../../one-shot/V37_RESULTS.md) |
| 任一加速蒸馏都能用速度替代质量验收 | Fast-5 有一档 Same150 非劣门失败；全谱 CFG 学生 s=1/s=1.5 Top-1 分别下降约3.17/7.83pp | 速度收益需逐强度、全指标检查；编码重建 MAE 不能独立预测下游质量 | 未过全谱门的加速配置 rejected。[证据](../../system/OVERALL_REPORT.md) |

## 未执行不等于失败

以下项目只能标为 `incomplete`：V4 S3/S4a、V5 Direct/ODE 摊销分支、V6 若干后续臂、V10 exp13/36、V11 d3/d4，以及部分被较早 gate 跳过的 encoder 或联合训练阶段。实现了代码或配置、冒烟通过、计划书存在，都不能替代完整训练和目标协议评测。明细见 [早期考古中的未执行路线](../../archive/historical/early-research/1111/weave/05_archaeology_and_unexecuted_routes.md)。

## 不能继续使用的宽泛说法

- “Q32 消除全部风格信息”应限定成“所测 Gram probe 接近随机基线”。
- “所有 SWD 监督均无效”忽略了零梯度实现和监督空间差异。
- “更大模型更差”应限定为特定源风格锁定、强度与训练目标。
- “剪枝 Decoder 全面提高质量”忽略 DINO-C/S 的小幅下降。
- “R6.3 已验证早停”错误。当前资料是计划而非执行结果。
- “闭集或 One-shot 全指标优于 StyleGallery”不成立。协议、内容匹配区间及外部方法输出口径必须同时核对。

V37 中 E0/E1 的独立 Artist/Movement-OOD 等内容对照属于负结果。之后报告中提到的 fresh F1 又是新的冻结评测，不应继续复制 2026-11-29 R3 汇总里的 `running_fresh_evaluation` 快照状态。F1 final 报告将新协议标为 `complete` 且 `missing_gates=[]`，但明确不是历史冻结合同复现。见 [S1审查](../../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md) 与 [F1 final JSON](../../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json)。
