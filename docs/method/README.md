# 方法与算法

本目录只维护算法定义、组件在推理路径中的作用以及目前可支持的机制解释。权重结构、张量接口和已核查配方见[E-Core](../system/final/01_E_CORE.md)、[P-Core](../system/final/02_P_CORE.md)，数值对照见[实验台账](../exp/EXPERIMENT_LEDGER.md)。旧的 `docs/archive/historical/early-research/Arch/README.md` 有部分架构叙事未经核验，不能作为算法证据或当前生产配方的来源。

经证据审计后保留的方法入口如下；本索引只给适用范围，结果数字在实验台账/权威训练合同维护一次。

1. [Stiefel Q32](STIEFEL_QUOTIENT.md)只压制测得的中心化二阶Gram相关；Q32仍携带空间布局信息。
2. [E/P双核与A3](DUAL_CORE_TRANSPORT.md)说明高内容E出口和E→A3→P重绘路径及固定权重起点反事实；两路在交接带不连续。
3. [Pool C](POOL_C.md)说明真实目标latent与合成源端Y16的配对数据合同，以及15%效果集中在高强度且有seed混杂。
4. [S10B](SPECTRAL_DECODER.md)给出固定latent收益、重建代价及不能单独归因频带机制的边界。
5. [推理调度](INFERENCE_SCHEDULE.md)区分λ/s/τ₀，明确名义步数与模型调用口径。
6. [训练目标](TRAINING_OBJECTIVES.md)索引Production损失与R6.1候选消融、EMA和早停边界；精确Production配方以[训练文档](../training/README.md)为准。

## 训练目标一览

| 组件 | 目标项 | 状态与完整定义 |
|---|---|---|
| E-Core | Smooth-L1 latent endpoint（β=.06）；Haar LH/HL/HH 高频差；冻结S10像素/感知bridge；VGG Moments/GSS、VGG/CNX Patch-SWD 与投影GAN | V35 production；精确门控/系数/优化次序见[E配方](../system/final/01_E_CORE.md)。Moments/GSS/GAN开关实验见[训练目标证据](TRAINING_OBJECTIVES.md)及R6.1单seed结果 |
| P-Core | Flow Matching latent pseudo-Huber（δ=.05）；弱Y16亮度结构项；隔步高τ端点patch-SWD；真实目标latent和15% Pool C | V35 C2 production；精确数据构造/更新/loss裁剪见[P配方](../system/final/02_P_CORE.md)。R6.1 SWD-off是候选，不等于production |
| A3 | 训练集目标统计的低频亮度/色度校准，无学习参数 | [算法](ANALYTIC_ANCHOR.md)；只用于E→P起点 |

这些项描述不同路径上的目标，并非统一loss；R6.1 factorial/readout与V35 production不得合并成一份训练配方。
