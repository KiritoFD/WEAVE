# 4090 WEAVE 运行总账与清理记录

> CSV 是**总账数据文件**，不是 Git 文档正文；通过引用本页查看说明与清理记录。交付文件SHA清单见 [delivery manifest](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv)。

更新时间：2026-12-09（北京时间）。清单来源为 4090 `/root/Workspace/WEAVE/runs`。CSV 保留文件相对路径，未解析 symlink 目录，避免把 adaptation release 指向的 canonical tree 重复计入。运行指标从 JSON 提取时保留 `source_json` 与 `json_pointer`；同一轮在 `eval.json`、`summary_arm.json`、report 中多次摘要的记录不会被当成独立实验数。

| 文件 | 内容 | 状态 |
|---|---|---|
| [全量研究总账CSV](WEAVE_RESEARCH_REGISTER_20261209.csv) | 175,147行：60,947个清理后文件记录 + 114,200行JSON来源/指标记录；用`row_type`区分。文件行含路径、bytes、mtime、inode/link、类别和保留建议；JSON行含source path与pointer。SHA仅对指定审计/备份文件收集，详见manifest。总行数不是独立实验数。 | 已生成 |
| [实验指标/状态来源表](WEAVE_EXPERIMENTS_20261209.csv) · [R4/R5筛选表](WEAVE_R4_R5_METRICS_20261209.csv) | 前者来自6,541个JSON；后者筛出R4/R5的13,040行，便于候选权重比较。重复report摘要通过source路径区分，不可直接当唯一实验数相加。 | 已生成 |
| [清理前全量 runs 文件账](WEAVE_RUNS_FILES_BEFORE_CLEANUP_20261209.csv) | 60,972 文件、355,605,860,747 B logical；原始扫描含相对路径、bytes、mtime、扩展名、实验目录、类别与初步处置建议；没有逐文件SHA。 | 清理前快照 |
| [清理后全量 runs 文件账](WEAVE_RUNS_FILES_AFTER_CLEANUP_20261209.csv) | 60,947 文件、325,580,105,379 B logical；一行对应一份文件记录，含路径、大小、时间、inode/link、分类与保留建议，不含逐文件SHA。 | 两批 checkpoint 清理后重新扫描 |
| [Checkpoint 文件类别/分组摘要](WEAVE_CHECKPOINT_FAMILIES_20261209.csv) | 按 runs 一级实验目录汇总文件数和逻辑字节。 | 来源为清理前全量台账；不能单独用它判断删除 |
| [JSON 解析错误](WEAVE_RUNS_JSON_PARSE_ERRORS_20261209.json) | `v6/v2_diagnosis/cpu_bench.json` 是空文件，无法解析。 | 保留该异常，不推断其实验结果 |
| [清理前后交付文件哈希](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv) | 本地CSV、收据和摘要文件的逐文件SHA256与字节数。 | 已生成 |
| [Checkpoint 清理候选计划](WEAVE_CHECKPOINT_CLEANUP_CANDIDATES_20261209.csv) | 原始 R4 step200/400 候选清单。路径上的周期快照已删除；见最终清理 ledger/receipt。 | 历史计划，执行状态以 final cleanup ledger 为准 |
| [最终清理逐文件台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv) | 实际删除的34个路径、删除前SHA/bytes、替代checkpoint与验证依据。 | 已执行并核验 |
| [R5 删除回执](WEAVE_CHECKPOINT_CLEANUP_R5_RECEIPT_20261209.json) / [R4 删除回执](WEAVE_CHECKPOINT_CLEANUP_R4_RECEIPT_20261209.json) | 两个类别的原始机器回执。 | 已执行 |

## 总体数字

全量总账为[研究总注册表](WEAVE_RESEARCH_REGISTER_20261209.csv)：每行用`row_type`区分文件库存与JSON证据行。JSON摘要可能重复，不可把记录行数解释为独立实验数。若需按时间、状态或指标筛选，使用 [R4/R5指标子集](WEAVE_R4_R5_METRICS_20261209.csv) 并回到 source JSON 核验。

清理前原始 inventory 为 60,972 个文件、355,605,860,747 B logical；清理后重新扫描为 60,947 个文件、325,580,105,379 B logical。前账使用当时保存的源 inventory，后账使用清理后重新扫描；审计输出在 runs 外部，不计入这两份快照。路径名 Unicode 规范化后，V19–V24 的315个 PNG 在前后清单中各出现一次且总字节完全一致；这是两次导出中的路径编码差异，逐字节文件与账本的34个 checkpoint 删除相符。R5 清理留下9个小标记文件共420 B。因此文件树净变化为少25个文件、30,025,755,368 B；实际删除的34个 checkpoint/resume 为30,025,755,788 B（约27.96 GiB）：

- R5 seed42 all-SWD-off：6 个 P 与 8 个 E 臂的普通 `resume.pt` 与同一步 `*_final_resume.pt` 模型张量重复。仅比较 P `model/ema` 与 E `model/disc`；未比较 optimizer/RNG 或 E `ema_shadows`。保留 final resume、EMA/online、JSON、评分与图像。
- R4.1：10 个已结束 P 臂的 step200/400 周期 resume 已被同臂 step500/600 `final_resume.pt` 取代。保留完整 final resume 状态、final/online/tail-SWA 权重、每臂四份 750 行评分、JSON、日志与报告。整体 R4 报告仍是 `PARTIAL_BLOCKED`。

本清理只覆盖这 34 个已验证路径；没有对 `runs/v35_final`、原始图像、raw 输出、metrics、report、缓存目录、DiT 或 ShanShui 运行目录做批量删除。R5 其它 EMA 轨迹仍保留，因为各轨迹在不同指标/强度上取舍不同，单 seed Test750 平均 CSD Top-1 不能定义“唯一最优”。R4 任何其它 checkpoint/数据文件须先有同组分数、终态状态及替代关系证据，才进入后续候选。

建议阅读顺序：先看[实验总览](EXPERIMENT_OVERVIEW.md)，再看这份总账、[R4.1结果报告](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5 scratch 分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)。checkpoint family 是大文件索引，不是删除名单；`checkpoint_cleanup_candidate_plan` 为清理前计划，已执行与未执行区分以最终 ledger 为准。
- [实际删除逐文件台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv)：只含执行后核实删除的34条路径，计划文件不能替代执行回执。
