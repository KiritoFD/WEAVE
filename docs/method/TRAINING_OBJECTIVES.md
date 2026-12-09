# 训练目标、损失消融与采纳边界

## 损失项与机制名称索引

| 路线/损失 | 当前算法或研究角色 | 实验证据入口 | 采纳边界 |
|---|---|---|---|
| E latent endpoint | 目标条件一步编辑，低强度较强内容保留，也可为P生成草稿；当前E从V22两档teacher池学习连续强度 | [E-Core训练权威说明](../system/final/01_E_CORE.md) §5–7；[训练谱系](../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) | 学生活动前向不使用DINO ≠ teacher/pool血缘从未使用DINO |
| P conditional Flow Matching | 以训练域真实latent为终点；结构用Y16/Q32，离散K8作风格原型 | [P-Core权威说明](../system/final/02_P_CORE.md) §2–5 | C2主配方不含E/A3 bridge终点 |
| Haar high-frequency / bridge | E内的频带目标以及冻结S10解码的RGB/感知桥；公式、触发与microbatch见E权威页 | [E-Core §6.2–6.4](../system/final/01_E_CORE.md) | 高频L1不等于只约束频带能量；冻结decoder参与loss不代表decoder更新 |
| Moments / GSS / GAN | R6.1 E 的单seed组件factorial；Moments为纹理统计、GSS为源Gram自相似、GAN为VGG/CNX投影判别器 | 下方表；[R6.1原始结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) | R6.1候选关SWD及开关状态不得套到V35 Production E |
| Y16 normalization / duration | R6.1 P的局部/全批Y16归一化及离散训练长度候选 | 下方表；[R6.1协议](../exp/EVALUATION_PROTOCOL.md#4-r61-研究候选的范围) | 单训练seed/强度互相冲突，未形成普适步数规则 |
| high-t endpoint Patch-SWD | Production P每隔一步，从tau=.60–.95有效项中顺序取最多6个，与主损失比较梯度并截断权重 | [P-Core §3.1](../system/final/02_P_CORE.md) | 代码为`hi_idx[:6]`，受batch拼接次序影响；随机/分层抽样均为未测试的新干预 |

R6.1报告中的对照数值只用于已评分工作点，不将不同EMA轨迹、seed、训练周期与推理点合并成同一次独立重复。指标Q和Cross/Same合同定义见[评价协议](../exp/EVALUATION_PROTOCOL.md)。

## E-Core 与 P-Core 解决不同的映射问题

E-Core 学习目标条件的一步 latent 编辑。闭集 V32 E 的学生从随机初始化训练 2,800 步，部署为独立高内容路径或 P 的目标草稿。其监督来自 latent 端点回归、结构/频带项与通过冻结解码链计算的图像域目标；伪标签池继承自旧教师，因此学生活动前向不使用 DINO 不等于所有监督祖先都无 DINO 血缘。E 的当前生产配方及精确权重来源，以[模型配方审计](../system/final/01_E_CORE.md)为准；P-Core 配方见[02](../system/final/02_P_CORE.md)。

Production P-Core 学习真实 latent 目标分布的条件 flow matching，包含 Y16 结构项、Pool C 与稀疏高强度 SWD。R6.1 的 P 研究基线关闭 S10 SWD。该矩阵使用一个训练 seed 42，不提供训练种子方差估计；各臂控制变量见[冻结配置](../../configs/training/r6_1_zero_copy.json)。这些结果不能直接取代 V35 已验收权重或证明所有配置都可删除 SWD。Production E 使用 VGG 与 ConvNeXt/RGB Patch-SWD；只有 R6.1 E 候选臂关闭 Patch-SWD，其 Moments/GSS/GAN 等开关仍在消融。“R6.1 Patch-SWD 关闭”不代表 Production E 关闭该损失，也不代表所有图像监督都关闭。

## E 的 R6.1 监督组件消融

R6.1 使用 seed 42。各损失系数与细节见[冻结配置](../../configs/training/r6_1_zero_copy.json)和[结果报告](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)。同 2,800 步、EMA .994、\(\lambda=.75\) 的结果显示：E111（Moments+GSS+GAN）综合分 Q=6.40166，Top-1=43.33%；E110（去 GAN）Q=6.26589，Top-1=30.83%，纯训练 18.85 降至 15.05 分钟；E001（GAN-only）Q=6.41424、Top-1=39.67%；E100（Moments-only）Q=6.30451、Top-1=37.83%；E010（GSS-only）Q=5.68448、Top-1=9.83%。E001 的 Q 略高于 E111，但分类率较低。E111 的三项组合不是把独立开关收益简单相加的最优解。

这些读数来自同 seed 单次训练和闭集 Test750 上的点估计，且不同臂可用 EMA/评测点并非都表达同一 Pareto 最优。它们可说明监督组成推动不同指标和成本，不足以形成跨 seed 的损失最小充分性定理。`Moments`、`GSS`、`GAN` 名称对应的训练代码实现由 E 训练入口界定，报告指标并不能单独定位它们的梯度机制。

## P 的 R6.1 Y16 与训练长度消融

P111 是 3,500 更新基线，P 的有效 batch/microbatch 为 256/128。固定 EMA .996、s=1.00，Y16 microbatch-local 分母相对全批分母令 Q 增 .04088，但 Top-1 低 1.17 个百分点；该 Q 增益在 s=.60 与 1.50 不复现。P2500 相对 P111 令 s=1 Top-1 提高 6.00 个百分点而 Q 下降 .04499；P5000 的 Q 与 Top-1 更低，LPIPS 则更高、表现更差（0.60383 对 0.59182）。训练更短或更长均没有形成所有强度一致的改进。

密集单 seed P111 曲线在已评的 25/35 checkpoints 中，s=.85 的最高 Q 位于 2,800 步，s=1.00 位于 3,200 步，目标 Top-1 的已测最高点均在 1,900 步。工作点指标峰值不同。事后在已观测子集上挑选的 2,800 步 minimax oracle 不是前瞻早停结果，后段评测缺失；不能写成已确认早停算法。

## EMA、训练动力学与仍未验证的假设

R6.1 矩阵保存多档 EMA，正式主表主要比较固定 EMA .994 或 .996。online 与 EMA 是不同权重，不能只凭 EMA 名称或 step 推断模型行为。现有密集 P 曲线固定用 EMA .996，并未构成 online-vs-EMA 完整对照。R6.3 计划包含2026-12-04的带日期执行增补；所链接的结果报告及raw产物未在当前checkout独立核验，因此保留为历史执行记录，不报告为完整实验或生产采用。

旧项目中的 oriented-HF gate 可以在历史日志重放中特定架构下重现一些选择步数，但其共享干线、LL/HF 梯度拆分与当前 SPADE/FiLM P 架构不同。没有证据证明旧门控规则真实省下训练更新，也没有跨 seed 的 R6 预测评估。内部量单调、能预测未来质量和干预该量导致更好的停止决策是三个不同命题。自动早停需独立训练 seed、预先确定 checkpoint 回传规则与质量目标、按净时间核算 probe，并在未参与阈值选择的 source-cluster holdout 验证。

R6.1 的汇总、协议、运行状态与原始机读台账见[R6.1 报告](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[矩阵快照](../performance/data/r6_1_matrix_snapshot.json)、[密集 P 曲线](../performance/data/r6_1_p_checkpoint_curve_test750.json)、[早停分析](../performance/data/r6_1_early_stop_analysis_20261203.json)。与现役权重、当前组件配方的区别见[E-Core](../system/final/01_E_CORE.md)和[P-Core](../system/final/02_P_CORE.md)。

早停证据分三层：训练内部量随更新变化、在控制已知step/LR后预测未来质量、以及按信号停止能在独立轨迹省下净训练成本并满足质量界。现有R6.1探针没有完成后两项；CPU probe的草稿/噪声起点/CFG不同于正式GPU评价。早期oriented-HF重放属于共享LL/HF干线架构，不是当前P的部署停止器，也没有证实节省更新数。要证明在线早停需多训练seed、独立source-cluster holdout、仅训练前缀输入、预注册返回checkpoint与质量容差，并将probe耗时扣入净节省。
