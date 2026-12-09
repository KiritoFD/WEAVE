# 4090 WEAVE 运行总账与清理记录

> CSV 是**总账数据文件**，不是 Git 文档正文；通过引用 `.md` 总括页查看说明与清理记录。原始清单/删除计划的 SHA receipt 在 CSV 相邻 JSON 中。

更新时间：2026-12-09（北京时间）。清单来源为 4090 `/root/Workspace/WEAVE/runs`。CSV 保留文件相对路径，未解析 symlink 目录，避免把 adaptation release 指向的 canonical tree 重复计入。运行指标从 JSON 提取时保留 `source_json` 与 `json_pointer`；同一轮在 `eval.json`、`summary_arm.json`、report 中多次摘要的记录不会被当成独立实验数。

| 文件 | 内容 | 状态 |
|---|---|---|
| [实验指标与运行状态总表](WEAVE_EXPERIMENTS_20261209.csv) | 114,200 行 JSON 来源记录，来自 6,541 个 JSON 文件。每行可追溯来源文件与 JSON pointer；总行数不是独立实验数。 | 已拉回并验收；1 个空文件解析错误见下列报告 |
| [清理前全量 runs 文件账](WEAVE_RUNS_FILES_BEFORE_CLEANUP_20261209.csv) | 60,972 文件、355,605,860,747 B logical；每项含相对路径、bytes、mtime、inode/link、文件类别及初始保留策略。 | 清理前快照 |
| [清理后全量 runs 文件账](WEAVE_RUNS_FILES_AFTER_CLEANUP_20261209.csv) | 60,947 文件、325,580,105,379 B logical；包含每文件 SHA256。 | 两批 checkpoint 清理后重新扫描 |
| [Checkpoint 文件类别/分组摘要](WEAVE_CHECKPOINT_FAMILIES_20261209.csv) | 按 runs 一级实验目录汇总文件数和逻辑字节。 | 来源为清理前全量台账；不能单独用它判断删除 |
| [JSON 解析错误](WEAVE_RUNS_JSON_PARSE_ERRORS_20261209.json) | `v6/v2_diagnosis/cpu_bench.json` 是空文件，无法解析。 | 保留该异常，不推断其实验结果 |
| [清理前 SHA manifest](WEAVE_RUNS_SHA256_BEFORE_20261209.json) / [清理后 SHA manifest](WEAVE_RUNS_SHA256_AFTER_20261209.json) | 对应 CSV、JSON 摘要和解析错误文件的 SHA256。 | 已回收 |
| [Checkpoint 清理候选计划](WEAVE_CHECKPOINT_CLEANUP_CANDIDATES_20261209.csv) | 原始 R4 step200/400 候选清单。路径上的周期快照已删除；见最终清理 ledger/receipt。 | 历史计划，执行状态以 final cleanup ledger 为准 |
| [最终清理逐文件台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv) | 实际删除的 34 个路径、删除前 SHA/bytes、替代 checkpoint、验证依据和结果。 | 已执行并核验 |
| [R5 删除回执](WEAVE_CHECKPOINT_CLEANUP_R5_RECEIPT_20261209.json) / [R4 删除回执](WEAVE_CHECKPOINT_CLEANUP_R4_RECEIPT_20261209.json) | 两个类别的原始机器回执。 | 已执行 |

## 总体数字

清理前的 `runs` 扫描为 60,972 个文件、355,605,860,747 B logical；清理后为 60,947 个文件、325,580,105,379 B logical。两批共删 34 个 checkpoint/resume，文件字节合计 30,025,755,788 B（约 27.96 GiB）：

- R5 seed42 all-SWD-off：6 个 P 与 8 个 E 臂的普通 `resume.pt` 与同一步 `*_final_resume.pt` 模型状态重复。比较范围仅为 P `model/ema`，E `model/disc`；未比较 E `ema_shadows`、optimizer 或 RNG。保留 final resume、每个 EMA/online、所有 JSON、分数与图像。
- R4.1：10 个已结束 P 臂的 step200/400 周期 resume 已被同臂 step500/600 `final_resume.pt` 取代。保留完整 final resume 状态、final/online/tail-SWA 权重、每臂四份 750 行评分、JSON、日志与报告。整体 R4 报告仍是 `PARTIAL_BLOCKED`。

本清理只覆盖这 34 个已验证路径；没有对 `runs/v35_final`、原始图像、raw 输出、metrics、report、缓存目录、DiT 或 ShanShui 运行目录做批量删除。R5 其它 EMA 轨迹仍保留，因为各轨迹在不同指标/强度上取舍不同，单 seed Test750 平均 CSD Top-1 不能定义“唯一最优”。R4 任何其它 checkpoint/数据文件须先有同组分数、终态状态及替代关系证据，才进入后续候选。

建议阅读顺序：先看[实验总览](EXPERIMENT_OVERVIEW.md)，再看这份总账、[R4.1结果报告](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5 scratch 分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)。checkpoint family 是大文件索引，不是删除名单；`checkpoint_cleanup_candidate_plan` 为清理前计划，已执行与未执行区分以最终 ledger 为准。
- [实际删除逐文件台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv)：仅包含执行后核实删除的34条路径，计划文件不能替代该回执。
