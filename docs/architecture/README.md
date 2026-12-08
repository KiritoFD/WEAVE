# 系统架构

CLEAVE 将高内容编辑与较强风格重绘分配给不同路径，共享 RGB 编码、结构条件和输出解码。完整系统架构图及图内模块名见[论文 Fig. 1](../paper_zh/figures/fig1_cleave_architecture_en.svg)。图和此页按现役 V35 闭集系统理解。

```mermaid
flowchart LR
  X[512×512 RGB] --> A0[A0 encoder]
  X --> C[灰度 ConvNeXt / Stiefel Q32]
  A0 --> Z[scaled latent z_s]
  Z --> E[E-Core]
  C --> E
  E -->|高内容编辑| D[S10B]
  E -->|重绘草稿| A3[A3 解析起点]
  A3 --> P[P-Core Flow]
  C --> P
  P --> D
  D --> Y[RGB 输出]
```

E-only 通过一次 E 前向和 S10B 输出图像，不调用 P。重绘请求经过 E 草稿、A3 解析校准、P 轨迹和 S10B。高内容与重绘路径采用不同尺度的结构信息，因此两者切换有离散 latent 跳变。

## 关键组件

| 模块 | 参数量 | 职责 |
|---|---:|---|
| A0 编码器 | 34,163,664 | RGB 编码到缩放 latent。生产计数含 encoder 与 quant_conv，排除未使用的 decoder/PQC |
| ConvNeXt-Tiny Stage-3 | 12,348,000 活跃参数 | 灰度结构表征及 Stiefel Q32，参数不参与训练 |
| E-Core | 11,131,268 | 单步编辑或给 P 提供目标定向草稿 |
| A3 | 0 | 训练先验下的低频亮度与色度统计调整 |
| P-Core | 44,540,532 | 在 16×16 粗空间条件下进行条件流式重绘 |
| S10B | 10,657,943 | scaled latent 到 RGB 的紧凑 decoder，参数含 checkpoint PQC |

E+P+S10B 为 66,329,743 个生成与解码参数；加上 A0、ConvNeXt 条件编码后，组件并集约 112,841,407 个参数。并集不表示每个请求都执行全部模块，也不能直接换算进程显存。

## 架构和数据接口

- [数据流](DATA_FLOW.md)定义 RGB、scaled latent、C64、Q32、Y16、A3、风格向量与输出的张量契约。
- [组件接口](COMPONENT_INTERFACES.md)指向各实现和权威组件说明。
- [模型说明](../model/README.md)解释网络结构与训练 lineage。
- [方法说明](../method/README.md)描述 Q32、双核、A3、Pool C、S10B 与推理 schedule。
- [训练和推理最佳配方](../exp/BEST_RECIPES.md)区分已验收生产配方、近期观测候选与推荐方案。

生产架构数字来自[系统与复现权威报告](../system/final/03_SYSTEM_AND_REPRODUCTION.md)。闭集固定 latent 消融及主张边界参见[R3 证据台账](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)。R6.1 的新候选不能依据最大单点替换 V35 生产架构。
