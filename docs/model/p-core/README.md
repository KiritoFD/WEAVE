# P-Core：条件 latent Flow 重绘

## 作用

P-Core 在条件流形上从噪声向真实目标 latent 积分。它避免把源图高分辨率跳连复制到重绘输出，只在 16×16 瓶颈接收 Stiefel Q32 与 Y16。P 的目标是强风格重绘，不承担 E 的低强度 identity 行为。

生产结构 `PCoreSLFUNet` 有 44,540,532 个参数，宽度为 208/416/624，8-head 瓶颈自注意力，417-D 全局风格和 5-way target 条件经 FiLM/SPADE 路由。训练、loss 和 Pool C 采样精确定义以[Final P-Core 说明](../../performance-final/02_P_CORE.md)为权威。

## 训练和推理边界

C2 Production P 采用纯噪声到真实 latent 的 Flow Matching、Pseudo-Huber 速度损失及权重 0.10 的 Y16 辅助。S10 pixel-space SWD 属于 C2 训练的一部分。后续 R5/R6/SWD-off 是新的训练消融，不可回写为 C2 的历史配方。部署以 E 草稿经 A3 后作为 `tau0` 起点，并用四分支 CFG 的 DPM-2M midpoint 六步。

名义步数不是实际调用数：midpoint 首步需额外一次速度计算。正式部署计数为 7 次四分支批量调用、28 次单条件等效 P 评价。

## 状态

- **Production**：C2/V35 Final P，44,540,532 参数、3500 updates、EMA 0.996。正式部署 P s=.72 已通过完整 750 任务质量门。
- **Best observed**：R6.1 P111 的密集单 seed 曲线在不同强度、指标上出现不同峰值；P2500 的目标识别率提高伴随 Q 下降。只能视为候选结果。
- **Recommended next**：沿用 C2/部署六步作基准。先补全曲线缺测点评价并预注册一个固定预算的独立 seed 对照；不得将回顾 oracle 转成自动早停规则。

配置、资产可用性和准确命令见[最佳配方](../../exp/BEST_RECIPES.md)。
