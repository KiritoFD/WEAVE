# CLEAVE / WEAVE 文档

当前只保留一套权威入口：**论文在根目录 [`icme2027/`](../icme2027/README.md)**；历史版本、试验快照和旧审查统一进入 [`archive/`](archive/README.md)。

## 当前入口

| 问题 | 入口 |
|---|---|
| 论文源码、PDF、图表与构建 | [`icme2027/`](../icme2027/README.md) |
| 系统架构与张量流 | [architecture/](architecture/README.md) |
| 模型组件与权重合同 | [model/](model/README.md) |
| 方法、损失与理论边界 | [method/](method/README.md) · [theory/](theory/README.md) |
| 系统结果与唯一训练配方 | [system/](system/README.md) · [training/V35 Production](training/V35_PRODUCTION.md) |
| 实验记录总括、阶段状态与索引 | [总括索引](exp/EXPERIMENT_OVERVIEW.md) · [完整问题台账](exp/EXPERIMENT_LEDGER.md) · [逐实验负结果](exp/negative-results/NEGATIVE_RESULTS.md) |
| 4090 磁盘占用与清理决策 | [WEAVE 存储决策表](exp/WEAVE_4090_STORAGE_DECISION_20261211.md) |
| 训练恢复与新域证据 | [training/](training/README.md) · [4090新域结果](ablation/ADAPT4090_RESULTS_20261209.md) |
| A/B/C 消融计划与结果 | [ablation/](ablation/plan.md) · [进度快照](ablation/progress.md) · [结论](ablation/conclusions.md) |
| 性能台账与 Pareto | [performance/](performance/README.md) |
| 复现、资产与部署 | [reproduction/](reproduction/README.md) · [engineering/](engineering/README.md) |
| 中文报告与演示 | [presentation/](presentation/README.md) |

## 状态分层

- **冻结生产基线**：V35 Final，E-Core 11.13M、P-Core 44.54M、S10B 10.66M；详细合同见 [system/final/](system/final/README.md)。
- **最近记录的研究状态**：A1–A5 固定权重矩阵已验收；B/C及多 seed 仍有未完成项。状态以 [消融进度](ablation/progress.md) 顶部时间戳为准，不把历史队列记录当成实时运行。
- **历史记录**：R6.1/R6.3、V8–V35、R3 审查和旧 PRISM 材料只用于追溯，不覆盖当前结论。

## 协议

- `test750 = Cross600 + Same150`；All750 只是同输出聚合，不是新的泛化集。
- 生成端 Zero-DINO 不等于训练祖先从未使用 DINO；裁判 DINO/CSD/CLIP/LPIPS 必须独立披露。
- 名义 6 步含 midpoint 首步，实际为 7 次 P 调用、28 个单条件等价评估加 1 次 E。
- S10 解码使用仓库 scaled latent，`decode_s10` 内部只除以 `.18215` 一次，PQC 恰好应用一次。
