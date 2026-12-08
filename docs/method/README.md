# 方法与算法

本目录只维护算法定义、组件在推理路径中的作用以及目前可支持的机制解释。权重结构、张量接口和已核查配方见[E-Core](../system/final/01_E_CORE.md)、[P-Core](../system/final/02_P_CORE.md)，数值对照见[实验台账](../exp/EXPERIMENT_LEDGER.md)。旧的 `docs/archive/historical/early-research/Arch/README.md` 有部分架构叙事未经核验，不能作为算法证据或当前生产配方的来源。

经证据审计后保留的主要方法主张如下。

1. [Stiefel 极分商与条件过滤](STIEFEL_QUOTIENT.md)约束输入特征的中心化二阶 Gram 通道，并保留可用的空间条件。它不声称生成 Q32 后所有画派信息消失。
2. [不对称双核传输](DUAL_CORE_TRANSPORT.md)为高内容编辑与强风格重绘指定不同计算路径。E 草稿、A3 与 P 的作用已有固定模型反事实支持，路径交界尚未连续。
3. [解析起点 A3](ANALYTIC_ANCHOR.md)在推理时以训练集先验调整低频亮度和色度，不增加可训练参数。它不把不同指标上的工作点取舍化成单一的“零成本质量提升”。
4. [S10B 频谱响应与固定 latent 对照](SPECTRAL_DECODER.md)说明为什么选择紧凑 decoder 作为 CLEAVE 输出组件，以及收益和重建代价。现有对照改变 decoder 整体，未单独识别某一频带或剪枝算子的因果贡献。
5. [Pool C 反向配对监督](POOL_C.md)记录它进入 P-Core 的目标构造、实际配比与可用的弱对照。15% 是现用配方选择，独立训练 seed 证据仍不足。
6. [推理强度与积分调度](INFERENCE_SCHEDULE.md)区分 \(\lambda\)、\(s\) 和 \(\tau_0\)，说明四分支 CFG 与名义步数的实际调用差别。
7. [训练目标与动力学](TRAINING_OBJECTIVES.md)汇总 E/P 监督的组件作用、R6.1 单 seed 消融与早停证据，区分正式配方、研究候选及未验证解释。
