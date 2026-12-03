# CLEAVE｜组件文档

**当前基线：V35 P8/P9，2026-11-27。** 文档按最终系统的责任边界维护，不按实验版本组织。每个组件首页都是当前权威说明；原始报告和 JSON 保留在证据库，历史结果不冒充当前配置。

**2026-11-28 整体报告**：[CLEAVE / WEAVE 整体实验报告](system/OVERALL_REPORT.md)，汇总闭集19档、Cross600/All750、One-shot、外部基线、独立审计与3060部署，并标明未完成项和无效指标。

**2026-11-29 专家交接**：[论文采纳模型的完整训练配方](performance-final/README.md)，包括E/P、Conditioning/A3、S10训练链、全部超参数、决策历史、资产核查与下一轮调参建议。

**2026-11-30 R3 实验状态**：[3060实验阵列完成项、未做项与阻塞](CLEAVE_PAPER_REVIEW_R3/EXPERIMENT_MATRIX_STATUS.md)，按逐任务证据和现场进程区分完成、在途、待执行及未确认停机原因。

## 当前工作与复现入口

| 要查的内容 | 权威入口 |
|---|---|
| 4090 R6.1 结果汇报：18 臂、144 个端点评测，另有 50 个密集曲线实测点 | [结果报告](CLEAVE_R6.1_RESULTS_20261203.md) · [早停 CPU 证据与验证计划](CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md) · [完整矩阵与部分曲线 Pareto](performance/figures/r6_1_canonical.html) · [配方与交接](CLEAVE_R6.1_4090_ZERO_COPY_TRAINING.md) |
| 3060 已测工程性能、质量门控及严格 CI 更正 | [优化结果](system/optimization/RESULTS.md) · [部署包](system/optimization/DEPLOYMENT.md) |
| 4090 R4.1 配方队列、时间快照、恢复与阻塞项 | [执行 runbook](system/optimization/training/R4_1_IMPLEMENTATION.md)；调参结束后再选最佳点更新图 |
| 现役 Final 训练配方及前置资产来源 | [E/P 配方与资产生产链](system/TRAINING_RECIPE.md) |
| 本地代码重构、仓库探查及提交记录 | [唯一维护计划](system/maintenance/PLAN.md) · [代码包索引](../exp/README.md) |
| 已归档补充评测和训练调参结果 | [Dense E/P](performance/dense_knob/REPORT.md) · [SWD消融](performance/swd_ablation/README.md) · [R4.1结果](performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md) |
| 历史资产清理考古及事故证据 | [2026-11-30归档](1130clean/README.md)，不代表新的清理授权或实时磁盘状态 |

运行快照保留在对应 runbook，维护待办保留在维护计划；本页负责导航，不重复复制运行计数或 ETA。

| 组件 | 解决的问题 | 文档 |
|---|---|---|
| E-Core | 1-NFE 高保真编辑；把 P 的起点推向目标画法 | [e-core](e-core/README.md) |
| P-Core | 粗尺度条件下的多步重绘；A3 起点与 Flow | [p-core](p-core/README.md) |
| Conditioning | 内容/风格信息的选择性保留；Q32 与 K8 | [conditioning](conditioning/README.md) |
| Decoder | 10.66M S10B；编辑 latent 的频谱响应 | [decoder](decoder/README.md) |
| System | 双核分工、完整前沿、评测、部署接口 | [system](system/README.md) · [3060 优化](system/3060_PROFILE_OPTIMIZATION.md) |
| One-shot | 未见画派与单参考图；独立研发 | [one-shot](one-shot/README.md) |

公共入口：[性能台账](performance/README.md) · [三联图](performance/figures/cleave_pareto_triptych.svg) · [论文](icme2027/) · [外部基线](baseline/) · [早期协议复现](reproduction/) · [资产清理](../cleanup.md) · [原始证据](archive/historical/README.md)。

## 文档维护原则

每个组件只维护一份简明、可复现的当前说明：职责 → 架构及接口 → 训练 → 独立贡献 → 失败路线 → 资产与来源。新实验先写原始报告和逐任务数据，再更新相关组件的结论；跨组件实验统一更新 System/Performance。版本号仅作为证据标识，不再创建 docs/v36、docs/v37 等顶层目录。未测内容明确标待验证，原始报告、配置、JSON 与历史负结果禁止覆盖。保留历史 Markdown 原件；若其跨目录链接已失效，可从[归档前固定快照](https://github.com/KiritoFD/WEAVE/tree/0e314629099b18d7f4a91ec4ca69507549eb279f/docs)查看。
