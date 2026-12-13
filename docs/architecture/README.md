# 系统架构

现行闭集主线是 V35 派生 HELIOS，由采纳的 E00 编辑核与 P11 重绘核组成。两核共享 RGB 编码、结构条件和 S10B 输出解码。论文 Fig. 1 与本页展示系统张量流，模型身份和配方以[最终配方](../training/V35_PRODUCTION.md)及[采纳权重记录](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准。历史 V35/P8 数值不自动代表 E00/P11。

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

## 数据流与张量接口

输入为 `RGB01: B×3×512×512`。A0 前处理变换到 `[-1,1]`，经冻结 encoder 和 `quant_conv` 取 posterior mean，再乘 `0.18215` 得 `z_s: B×4×64×64` scaled latent。生产 S10B 接收 scaled latent；使用 `decode_s10` 在内部反缩放并应用 checkpoint 自带 PQC 一次。

灰度源图进入冻结 ImageNet ConvNeXt-Tiny Stage 3，计算 `Q32: B×32×16×16`；目标标签和场景 key 训练路由使用 K8 的417维条件，P 推理按采纳配方使用 K1 均值。Q32限制二阶通道相关，不保证去除所有风格信息。E另接 `C64`，P另接 `Y16`。各条件的来源与限制见[Conditioning](../conditioning/README.md)和[最终系统复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)。

| 组件 | 输入 → 输出 | 实现 / 契约 |
|---|---|---|
| A0 | RGB01 → scaled `z_s [B,4,64,64]` | RGB先到`[-1,1]`，posterior mean×`.18215`；[A0](../model/README.md#a0-encoder) · [`src/utils/vae.py`](../../src/utils/vae.py) |
| Q32/K8 | 256px灰度 → Q32 `[B,32,16,16]`；目标派/scene key → 417-D | [`src/model/conditioning.py`](../../src/model/conditioning.py)、ConvNeXt、K8 bank；训练/运行资产不等于生成器参数 |
| E-Core | scaled `z_s`、C64、Q32、目标、λ、噪声 → `z_E [B,4,64,64]` | [`src/model/e_core.py`](../../src/model/e_core.py)、[`src/model/student.py`](../../src/model/student.py)；细节见[E-Core证据](../e-core/README.md) |
| A3 | `z_E`、目标统计 → `z_A3` | 低频亮度/色度先验仿射校准，0可训练参数；[`stage_a_startpoint.py`](../../exp/v34_frontier/stage_a_startpoint.py) |
| P-Core | `z_t`、t、Y16、Q32、417-D style、target、gamma/layout → velocity | [`exp/v29_biglittle/pcore_model.py`](../../exp/v29_biglittle/pcore_model.py)；FM结构与证据见[P-Core](../p-core/README.md) |
| S10B | scaled latent → RGB01 | `decode_s10`内部反缩放，PQC恰好一次；[Decoder合同](../decoder/README.md) · [`src/utils/vae.py`](../../src/utils/vae.py) |
| 评价 | Test750 = Cross600 + Same150 | 分开报告Cross/Same；依据[评价协议](../exp/EVALUATION_PROTOCOL.md) |

模型族入口见[模型组件](../model/README.md)，算法与损失见[方法](../method/README.md)，训练合同与资产重建见[training](../training/README.md)、[最终配方](../training/V35_PRODUCTION.md)和[资产重建说明](../training/ASSETS_AND_REBUILD.md)。

## 路径、旋钮与评价边界

E高内容路径接S10B，一次E前向，不调用P。重绘路径先用A3校准E draft，再以P flow trajectory 重绘，最后接S10B。旋钮 `λ`（E编辑强度）、`s`（P全链路工作点）、`tau0`（P起点混噪比例）和离散solver steps是不同参数，不能混用或由一个名义步数替代NFE。

发布六步P solver含 midpoint首步，会有7次四分支batched P调用；每次四分支一次4B前向，即28次单条件等价P评估，另有1次E评估，合计29 NFE。此为代码结构计数；如报告运行时NFE，必须由实际runtime hook核实。

E-only与重绘使用不同结构尺度，切换存在离散latent跳变。Test750须分列Cross600和Same150，可附All750但不能把它当新的泛化集合。One-shot、holdout、新域或不同裁判/分辨率各自独立协议，不合并排行榜。

参数与张量接口数字描述组件实现，不表示每条路径都会运行全部模块。P8 调度、NFE 和其工作点表属于历史评测记录，P11 的最终推理旋钮以[最终配方](../training/V35_PRODUCTION.md)及其引用的评测数据为准。闭集固定 latent 消融及主张边界参见[R3 证据台账](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)。
