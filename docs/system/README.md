# 系统总览：HELIOS 双核闭集交付

当前系统是由 V35 发展而来的 HELIOS，面向五种固定 WikiArt 画派。胜出模型为 E-Core `E00_pixel4_frozen` + P-Core
`P11_dc65_k8`，共享 A0 编码器和 S10B 解码器。旧 Vxx/C2 权重与训练资产属于历史，除经明确登记的固定教师输入外不再作为当前路线。

## 推理结构

```text
RGB source -> A0 + 当前条件编码
                    |
                    v
          E-Core E00 (11.13M)
            /             \
       E-only          A3 起点 -> P-Core P11 (44.54M)
            \             /
                S10B -> RGB
```

E-only 用于内容保持较强的工作区；E 输出也可以成为 P 的目标草稿。需要强重绘时按当前合同执行 E→A3→P，P11 推理使用 K1 均值条件与 2B 调度。A3
是起点变换，不是第三个训练网络。精确强度档位和必要旋钮以[采纳记录](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)及[唯一训练配方](../training/V35_PRODUCTION.md)为准。

## 最终组件

| 组件 | 当前身份 | 说明 |
|---|---|---|
| E-Core | E00，11.13M | 2,800 updates，EMA β=.994；高内容编辑及 P 草稿 |
| P-Core | P11，44.54M | 3,500 updates，EMA β=.996，`drop_content=.65`；均衡与深重绘 |
| A0 | 艺术微调 encoder | RGB 到 scaled latent；与公共原版 VAE 权重身份不同 |
| Conditioning | Q32，K8/417-D、K1 均值与 A3 先验 | 训练与推理条件各有独立张量和消费合同 |
| S10B | 10.66M decoder | 最终 scaled latent 解码；PQC 在包装内恰好应用一次 |

各模块结构、数据形状和负结果见
[E-Core](../e-core/README.md)、[P-Core](../p-core/README.md)、[Conditioning](../conditioning/README.md)、[Decoder](../decoder/README.md)、[模型索引](../model/README.md)与[架构页](../architecture/README.md)。

## 证据和限制

- 主协议 `Test750` 由 600 个 Cross600 任务与 150 个 Same150 控制组成；分组汇报。对 C、DINO-S、CSD Top-1 各自按 `0.8×Cross600 + 0.2×Same150` 聚合，再计算一次非线性 All750 BSS；不平均 split-level BSS。指标源和工作点索引以 [性能入口](../performance/README.md)为准。
- 投稿候选报告 P11 在 `s=.90` 的 All750 BSS `.6734`、All750 Top-1 `84.00%`（Cross600 `80.67%`、Same150 `97.33%`）；在 `s=1.25` 的 All750 Top-1 `92.40%`。更高风格命中伴随内容保持下降，不能把不同档位拼作单个全面胜出模型。
- `Holdout-750` 并非完全 artist-disjoint；Test750 参与过开发。不同数据域、旧 V35 C2、其他 decoder 协议和新域实验各自保留边界。
- 论文工作点由 [冻结投稿资产](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)登记。CMT 原始上传字节未核验时，投稿状态仍标记
  `SUBMITTED_BYTES_UNVERIFIED`。

## 训练与重建

从[唯一训练配方](../training/V35_PRODUCTION.md)取得 E00/P11 随机初始化配置和验证命令；旧 warm-start/resume 仅为历史证据，不是当前训练门槛。从[资产与重建说明](../training/ASSETS_AND_REBUILD.md)及[机器资产清单](../reproduction/ASSET_MANIFEST.md)确认 cache、固定输入和构建入口。配置预检查或短 smoke 不等于全量 CUDA 训练与质量验收。
