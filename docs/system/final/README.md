# HELIOS 历史证据索引

现行闭集系统是 V35 派生 HELIOS，由 `E00_pixel4_frozen` 与 `P11_dc65_k8` 构成。模型权重、真实训练请求、P11 的 K1+2B 推理合同及 warm-start 状态只以[最终训练配方](../../training/V35_PRODUCTION.md)和[采纳权重记录](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准。运行资产与缓存构建以[资产重建登记](../../training/ASSETS_AND_REBUILD.md)及[资产清单](../../reproduction/ASSET_MANIFEST.md)为准。

本目录原专家交接报告记录了此前 V32 E、C2 P、P8 调度、V35 质量选择和训练数据审计。这里保留其机制解释、指标和失败路线供历史研究复核，不再维护第二套现行配方。报告中的“当前/现役”描述各自核查时点；C2/P8 权重与结果不代表 E00/P11。

| 页面 | 历史信息范围 |
|---|---|
| [01 · E-Core](01_E_CORE.md) | V32 `ECore_NoDINO` 监督血缘、模型接口、训练损失和当时的资产缺口 |
| [02 · P-Core](02_P_CORE.md) | C2 权重、采样与训练目标，P8 调度和历史质量曲线 |
| [03 · 系统与复现边界](03_SYSTEM_AND_REPRODUCTION.md) | 通用张量流、A0/A3/S10B 接口、历史 P8 推理审计和当时资产盘点 |
| [04 · 选择证据与负结果](04_EVIDENCE_AND_TUNING.md) | 实验演变、负结果、协议限制及已经归档的专家候选建议 |

组件机制入口：[系统架构](../../architecture/README.md)、[模型组件](../../model/README.md)、[E-Core](../../e-core/README.md)、[P-Core](../../p-core/README.md)、[Conditioning](../../conditioning/README.md)、[Decoder](../../decoder/README.md)。历史研究导航见[实验总览](../../exp/EXPERIMENT_OVERVIEW.md)和[负结果台账](../../exp/negative-results/NEGATIVE_RESULTS.md)。
