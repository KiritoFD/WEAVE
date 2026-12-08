# CLEAVE / WEAVE 文档

当前只保留一套权威入口：**论文在根目录 [`icme2027/`](../icme2027/README.md)**；历史版本、试验快照和旧审查统一进入 [`archive/`](archive/README.md)。

## 当前入口

| 问题 | 入口 |
|---|---|
| 论文源码、PDF、图表与构建 | [`icme2027/`](../icme2027/README.md) |
| 系统架构与张量流 | [architecture/](architecture/README.md) |
| 模型组件与权重合同 | [model/](model/README.md) |
| 方法、损失与理论边界 | [method/](method/README.md) · [theory/](theory/README.md) |
| 现行系统与训练配方 | [system/](system/README.md) |
| 实验总账、负结果与最佳配方 | [exp/](exp/EXPERIMENT_LEDGER.md) |
| 正在执行的 A/B/C 消融 | [ablation/](ablation/plan.md) · [进度](ablation/progress.md) · [结论](ablation/conclusions.md) |
| 性能台账与 Pareto | [performance/](performance/README.md) |
| 复现、资产与部署 | [reproduction/](reproduction/README.md) · [engineering/](engineering/README.md) |
| 中文报告与演示 | [presentation/](presentation/README.md) |

## 状态分层

- **冻结生产基线**：V35 Final，E-Core 11.13M、P-Core 44.54M、S10B 10.66M；详细合同见 [system/final/](system/final/README.md)。
- **活跃研究**：A1–A5 冻结权重矩阵已验收；B1/B2 三 seed 与 P/C 仍在推进，见 [消融进度](ablation/progress.md)。
- **历史记录**：R6.1/R6.3、V8–V35、R3 审查和旧 PRISM 材料只用于追溯，不覆盖当前结论。

## 协议

- `test750 = Cross600 + Same150`；All750 只是同输出聚合，不是新的泛化集。
- 生成端 Zero-DINO 不等于训练祖先从未使用 DINO；裁判 DINO/CSD/CLIP/LPIPS 必须独立披露。
- 名义 6 步含 midpoint 首步，实际为 7 次 P 调用、28 个单条件等价评估加 1 次 E。
- S10 解码使用仓库 scaled latent，`decode_s10` 内部只除以 `.18215` 一次，PQC 恰好应用一次。
