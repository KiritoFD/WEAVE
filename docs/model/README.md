# CLEAVE 模型组件

本目录按现役模型职责维护入口。现行闭集系统是 V35 派生 HELIOS，采纳 E-Core 为 `E00_pixel4_frozen`，P-Core 为 `P11_dc65_k8`。参数、结构、latent 合约与历史 lineage 见各组件页；当前训练与推理合同以[最终配方](../training/V35_PRODUCTION.md)和[采纳权重记录](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准。历史候选、One-shot 或单 seed 研究臂不属于当前交付模型。

| 组件 | 当前闭集身份 | 组件说明 |
|---|---|---|
| Encoder | 艺术微调 A0，34,163,664 活跃参数 | 本页 § A0 |
| E-Core | `E00_pixel4_frozen`，11,131,268 参数，2800 updates，EMA β=.994 | [单步编辑与草稿生成](../e-core/README.md) |
| P-Core | `P11_dc65_k8`，44,540,532 参数，3500 updates，EMA β=.996 | [latent Flow Matching 重绘](../p-core/README.md) |
| Conditioning | ConvNeXt Q32 与闭集 K8/417-D | [条件表征与路由](../conditioning/README.md) |
| Decoder | S10B 10,657,943 参数，含 PQC | [缩放 latent 解码合同](../decoder/README.md) |

系统级接口见[架构和张量流](../architecture/README.md)。唯一当前训练合同见[最终配方](../training/V35_PRODUCTION.md)；[E-Core 历史与 lineage](../system/final/01_E_CORE.md)、[P-Core 历史证据](../system/final/02_P_CORE.md)及[系统复现边界](../system/final/03_SYSTEM_AND_REPRODUCTION.md)用于解释组件机制和先前实验，不覆盖采纳权重身份。

## 明确边界

- E 学生的活动训练和推理前向不调用 DINO。它的 V22 教师伪标签有 DINO 历史血缘。
- P-Core 的最终训练目标是 Noise-to-Data latent Flow Matching。它不以 V22 输出作最终 Flow target。在线推理没有 DINO 条件。
- A3 是零参数的推理统计算子，不是第三个生成网络，也不在 E-only 路径运行。
- S10B 固定 latent 目标 Top-1 提升并不等于对所有内容、重建和风格指标全面占优。
- 每条数值必须标出闭集、One-shot、F1、R6.1 等协议、任务计数、真实/插值工作点和权重类型。

## A0 encoder

A0 将 RGB01 变换到 `[-1,1]`，经冻结 VAE encoder 与 `quant_conv`，取 posterior mean 并乘 SD1.5 `0.18215` scaling factor，输出 `B×4×64×64` scaled latent。活跃 encoder 参数为 34,163,664；资产路径 `runs/a0/a0_encoder_only.pt`。生产使用艺术微调 A0，不等同官方 SD0 encoder。

A0 在推理时进行 RGB 编码；V35 E/P训练消耗已编码 latent/cache，因此 A0前向不计入每个训练step的计算成本。加载、资产版本和复现限制见[系统复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)、[资产清单](../reproduction/ASSET_MANIFEST.md)及实现[`src/utils/vae.py`](../../src/utils/vae.py)。该encoder-only资产未提供原A0预训练的完整optimizer/数据轨迹，不据此补造训练步数或学习率。
