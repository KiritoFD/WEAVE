# CLEAVE 模型组件

本目录按现役模型职责维护入口。参数、结构、latent 合约与训练 lineage 以各组件页及 `docs/performance-final/` 权威交接为准。不要把历史候选、One-shot 或 R6.1 单 seed 臂混作闭集生产模型。

| 组件 | 当前闭集身份 | 组件说明 |
|---|---|---|
| Encoder | 艺术微调 A0，34,163,664 活跃参数 | [A0 输入与缩放 latent](encoder/README.md) |
| E-Core | 11,131,268 参数，2800 updates，EMA β=.994 | [单步编辑与草稿生成](e-core/README.md) |
| P-Core | C2 44,540,532 参数，3500 updates，EMA β=.996 | [latent Flow Matching 重绘](p-core/README.md) |
| Conditioning | ConvNeXt Q32 与闭集 K8/417-D | [条件表征与路由](conditioning/README.md) |
| Decoder | S10B 10,657,943 参数，含 PQC | [缩放 latent 解码合同](decoder/README.md) |

系统级接口见[架构和张量流](../architecture/README.md)。单一正式/最佳候选配方见[最佳训练配方](../exp/BEST_RECIPES.md)。它链接到 [E 配方与 lineage](../performance-final/01_E_CORE.md)、[P 配方](../performance-final/02_P_CORE.md) 及 [完整系统/复现说明](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。

## 明确边界

- E 学生的活动训练和推理前向不调用 DINO。它的 V22 教师伪标签有 DINO 历史血缘。
- P-Core 的最终训练目标是 Noise-to-Data latent Flow Matching。它不以 V22 输出作最终 Flow target。在线推理没有 DINO 条件。
- A3 是零参数的推理统计算子，不是第三个生成网络，也不在 E-only 路径运行。
- S10B 固定 latent 目标 Top-1 提升并不等于对所有内容、重建和风格指标全面占优。
- 每条数值必须标出闭集、One-shot、F1、R6.1 等协议、任务计数、真实/插值工作点和权重类型。
