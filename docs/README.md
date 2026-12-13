# WEAVE 文档导航

当前唯一交付主线是 V35 派生 HELIOS，E00 + P11。根[README](../README.md)介绍系统和常用入口；本页按问题链接到各领域权威说明。`icme2027/`
是冻结论文目录，不属于日常配方或运行状态文档。

| 需要了解 | 权威入口 |
|---|---|
| 从安装到评测的当前运行链 | [安装](../INSTALL.md) · [复现](../REPRODUCE.md) · [评测协议](reproduction/EVALUATION.md) |
| 当前模型、组件与张量接口 | [系统](system/README.md) · [模型](model/README.md) · [架构](architecture/README.md) |
| E-Core、P-Core、条件和解码 | [E-Core](e-core/README.md) · [P-Core](p-core/README.md) · [Conditioning](conditioning/README.md) · [Decoder](decoder/README.md) |
| 唯一训练配方与缓存构建 | [训练导航](training/README.md) · [V35 Production 配方](training/V35_PRODUCTION.md) · [资产与重建](training/ASSETS_AND_REBUILD.md) |
| 权重、源数据、公共依赖和机器路径 | [资产清单](reproduction/ASSET_MANIFEST.md) · [复现说明](reproduction/README.md) |
| 实验经过、证据与失败结论 | [研究总览](exp/EXPERIMENT_OVERVIEW.md) · [实验台账](exp/EXPERIMENT_LEDGER.md) · [负结果](exp/negative-results/NEGATIVE_RESULTS.md) |
| 规范化实验与性能数据 | [实验机器索引](exp/data/research_experiments.json) · [性能入口](performance/README.md) |
| 维护、运行设施与项目收束 | [工程导航](engineering/README.md) · [训练设施](engineering/TRAINING_INFRA.md) · [收束报告](engineering/PROJECT_CLOSURE.md) · [清理入口](../cleanup.md) |
| 历史原始资料和复现等级 | [归档说明](archive/README.md) |
| 中文报告与演示 | [演示导航](presentation/README.md) |

## 当前合同

- **当前模型**：E-Core `E00_pixel4_frozen`、P-Core `P11_dc65_k8`、A0、Q32/K8 条件、A3 与
  S10B。最终权重身份和论文工作点见[采纳记录](../icme2027/ADOPTED_CKPT_AND_RECIPE.md)。
- **当前训练合同**：[V35_PRODUCTION.md](training/V35_PRODUCTION.md) 是唯一配方权威；历史 V35 C2 和其他版本参数均不得覆盖
  E00/P11 的真实配置。
- **评测协议**：Test750 固定 Cross600 + Same150；两组分报。对 C、DINO-S、CSD Top-1 各自计算 `All750 = 0.8×Cross600 + 0.2×Same150`，然后由这三个聚合值计算一次非线性 BSS；不能对 split-level BSS 加权。详见[评测合同](reproduction/EVALUATION.md)。
- **解码**：S10 接收仓库约定的 scaled latent。走 `decode_s10`，`.18215` 缩放与 checkpoint 自带的 PQC 恰好各应用一次。
- **历史研究**：已淘汰路线继续以配置、代码、指标和必要代表性证据归档，不等于现行可运行模型。复现等级和缺项记在实验与资产台账中。
- **投稿**：`../icme2027/` 文件冻结。上传 PDF/ZIP 字节尚未经 CMT 原始记录核验，状态为 `SUBMITTED_BYTES_UNVERIFIED`。
