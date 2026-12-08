# 训练目标、损失消融与采纳边界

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
