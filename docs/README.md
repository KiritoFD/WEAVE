# CLEAVE / WEAVE 文档导航

本目录按架构、模型、方法、理论、实验、工程与复现职责组织。V35 Final 是经完整门控的闭集生产基线；R6.1 是 4090 单 seed 研究矩阵，含 18 臂、144 个 Test750 端点评测和不完整密集曲线。当前 A/B/C 消融按独立训练合同维护，运行状态见[消融进度](ablation/progress.md)，结论以验收记录为准。R6.3 计划内含带日期的执行记录，其所指结果报告及原始产物在当前 checkout 尚未核验。

## 核心入口

| 需要回答的问题 | 唯一权威入口 |
|---|---|
| 系统由哪些路径组成、张量如何流动 | [系统架构](architecture/README.md) · [数据流](architecture/DATA_FLOW.md) · [组件接口](architecture/COMPONENT_INTERFACES.md) |
| 各个权重及条件模块怎样实现 | [模型总览](model/README.md) · [E-Core](model/e-core/README.md) · [P-Core](model/p-core/README.md) · [Conditioning](model/conditioning/README.md) · [A0 Encoder](model/encoder/README.md) · [S10B Decoder](model/decoder/README.md) |
| 核心算法为何有效、在何处失效 | [方法总览](method/README.md) · [理论边界](theory/README.md) |
| 哪些实验支持研究结论、哪些路线失败 | [实验台账](exp/EXPERIMENT_LEDGER.md) · [负结果](exp/negative-results/README.md) |
| 当前正式、最佳观测与下一轮配方 | [最佳配方](exp/BEST_RECIPES.md) |
| 当前消融测了什么、还缺什么、如何恢复 | [消融计划](ablation/plan.md) · [运行进度](ablation/progress.md) · [实测结论](ablation/conclusions.md) · [训练合同](ablation/training_contract.md) |
| 如何从现有资产重现已核结果 | [复现导航](reproduction/README.md) · [工程导航](engineering/README.md) |
| 论文、中文报告与可编辑演示 | [论文](paper/README.md) · [展示与报告](presentation/README.md) |
| 如何阅读数据、边界与修订事项 | [本次审计报告](AUDIT_REPORT.md) |

## 证据快照

- [整体实验报告](system/OVERALL_REPORT.md) 描述 V35 闭集前沿、One-shot、F1 新合同及 3060 部署门控。
- [R6.1 单 seed 训练矩阵](CLEAVE_R6.1_RESULTS_20261203.md) 描述 18 个训练臂、纯训练耗时、质量取舍和部分密集曲线。
- [R6.1 早停审计](CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md) 区分单轨迹事后观察、跨协议 CPU 探针及尚未验证的 online stop。
- [当前 A/B/C 消融](ablation/plan.md) 的[进度](ablation/progress.md)记录新 A 的 177/177 臂验收及后续 B/C 工作；[结论](ablation/conclusions.md)与[训练合同](ablation/training_contract.md)分列历史 25 臂、旧大 batch 和新小 batch 三 seed 矩阵，训练完成与质量验收分别登记。
- [R6.3 计划与历史执行记录](CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md)含 2026-12-04 的执行增补；其链接的结果报告在本 checkout 缺失，不能据此宣称完整结果已复核、当前远端仍在运行或已通过生产验收。
- [R3 论文审查总账](CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md) 与 [主张重写审查](CLEAVE_PAPER_REVIEW_R3/02_PAPER_REWRITE.md) 记录近期固定 latent、起点析因、Decoder 与 F1 合同边界。
- [生产配方专家交接](performance-final/README.md) 保留 E/P/S10/A3 的详细实现、资产血缘和复现限制。

## 图表与协议

- [现役质量、风格与速度 Pareto 图](performance/figures/cleave_pareto_latest.svg) 与 [Pareto 协议](performance/pareto.md)。
- [R6.1 研究 Pareto SVG](performance/figures/r6_1_training/r6_1_pareto.svg)、[部分矩阵 HTML](performance/figures/r6_1_canonical.html)、[逐点矩阵 JSON](performance/data/r6_1_matrix_snapshot.json)。R6 子图是独立训练合同，不并入 V35 生产前沿。
- [全任务 Test750 定义](../eval_protocol/tasks_750.json) 为 Cross600 和 Same150。独立 F1 Artist-Holdout-750 和 One-shot 另用自己的 source、reference 与统计协议。
- [机器可读实验索引](exp/data/experiment_index.json) 提供代表性实验条目的筛选入口。

## 历史与维护

版本编号仅作为实验 ID。当前 checkout 不含曾被链接引用的 `docs/archive/historical/` 子树。对应路线由仍存在的 `docs/1111/weave/`、`docs/1130clean/`、R3 审计和当前实际产物提供二级或更新证据；缺失原始 checkpoint/报告不以记忆或 Git 记录伪装为已复核资产。`docs/Arch/README.md` 是保留的历史英文论述，不作为当前唯一证据或配方来源。新架构索引放在 Windows 大小写独立的 [`architecture/`](architecture/README.md) 路径。

不改写、搬移或覆盖原始逐任务数据、历史实验文件、checkpoints、训练代码和数据缓存。复训与部署先核 [资产清理清单](../cleanup.md) 及 [复现条件](reproduction/README.md)。
