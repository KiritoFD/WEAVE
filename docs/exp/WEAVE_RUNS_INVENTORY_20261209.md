# 4090 WEAVE 运行总账与清理记录

> CSV 是**总账数据文件**，不是 Git 文档正文；通过引用本页查看说明与清理记录。交付文件SHA清单见 [delivery manifest](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv)。

更新时间：2026-12-09（北京时间）。清单来源为 4090 `/root/Workspace/WEAVE/runs`。CSV 保留文件相对路径，未解析 symlink 目录，避免把 adaptation release 指向的 canonical tree 重复计入。运行指标从 JSON 提取时保留 `source_json` 与 `json_pointer`；同一轮在 `eval.json`、`summary_arm.json`、report 中多次摘要的记录不会被当成独立实验数。

| 文件 | 内容 | 状态 |
|---|---|---|
| [全量研究总账CSV](WEAVE_RESEARCH_REGISTER_20261209.csv) | 175,106行：60,906个最终文件记录 + 114,200行JSON来源/指标记录；用`row_type`区分。文件行含路径、bytes、mtime、inode/link、类别和保留建议；JSON行含source path与pointer。SHA仅对指定审计/备份文件收集，详见manifest。总行数不是独立实验数。 | 已生成 |
| [实验指标/状态来源表](WEAVE_EXPERIMENTS_20261209.csv) · [R4/R5筛选表](WEAVE_R4_R5_METRICS_20261209.csv) | 前者来自6,541个JSON；后者筛出R4/R5的13,040行，便于候选权重比较。重复report摘要通过source路径区分，不可直接当唯一实验数相加。 | 已生成 |
| [清理前全量 runs 文件账](WEAVE_RUNS_FILES_BEFORE_CLEANUP_20261209.csv) | 60,972 文件、355,605,860,747 B logical；原始扫描含相对路径、bytes、mtime、扩展名、实验目录、类别与初步处置建议；没有逐文件SHA。 | 清理前快照 |
| [最终清理后全量 runs 文件账](WEAVE_RUNS_FILES_AFTER_CLEANUP_20261209.csv) | 60,906 文件、313,189,799,109 B logical；包含R5、R4周期resume、第二批R5 resume和R6.1重复smoke清理后的增量总账，字段有路径、大小、时间、inode/link、分类与建议，不含逐文件SHA。 | 初始清理后扫描为底表，按后续逐文件回执增量扣账 |
| [Checkpoint 文件类别/分组摘要](WEAVE_CHECKPOINT_FAMILIES_20261209.csv) | 按 runs 一级实验目录汇总文件数和逻辑字节。 | 来源为清理前全量台账；不能单独用它判断删除 |
| [JSON 解析错误](WEAVE_RUNS_JSON_PARSE_ERRORS_20261209.json) | `v6/v2_diagnosis/cpu_bench.json` 是空文件，无法解析。 | 保留该异常，不推断其实验结果 |
| [清理前后交付文件哈希](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv) | 本地CSV、收据和摘要文件的逐文件SHA256与字节数。 | 已生成 |
| [Checkpoint 清理候选计划](WEAVE_CHECKPOINT_CLEANUP_CANDIDATES_20261209.csv) | 原始 R4 step200/400 候选清单。路径上的周期快照已删除；见最终清理 ledger/receipt。 | 历史计划，执行状态以 final cleanup ledger 为准 |
| [最终清理逐文件台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv) | 首两批删除的34个路径、删除前SHA/bytes、替代checkpoint与验证依据。 | 已执行并核验 |
| [第一批R5删除回执](WEAVE_CHECKPOINT_CLEANUP_R5_RECEIPT_20261209.json) / [R4删除回执](WEAVE_CHECKPOINT_CLEANUP_R4_RECEIPT_20261209.json) | 14个同step重复R5 resume和20个R4周期resume。第二批R5终态resume与R6.1旧smoke去重见下文回执。 | 已执行 |

## 总体数字

全量总账为[研究总注册表](WEAVE_RESEARCH_REGISTER_20261209.csv)：175,106行，含60,906份最终文件记录与114,200行JSON证据。每行用`row_type`区分文件库存与JSON证据行。JSON摘要可能重复，不可把记录行数解释为独立实验数。若需按时间、状态或指标筛选，使用 [R4/R5指标子集](WEAVE_R4_R5_METRICS_20261209.csv) 并回到 source JSON 核验。

清理前原始 inventory 为60,972个文件、355,605,860,747 B；第一轮后扫描为60,947个文件、325,580,105,379 B。路径名Unicode规范化后，V19–V24的315个PNG前后数量和总字节一致，属于导出路径编码变化。第一轮删除34个checkpoint/resume、30,025,755,788 B；清理期间新增9个420 B标记文件，故该轮tree净减30,025,755,368 B。其后删除10个已结束R5终态resume、9,599,044,646 B，以及31个R6.1 smoke精确重复初始化权重、2,791,261,624 B。累计删除75个checkpoint/resume/重复初始化权重、42,416,062,058 B（约39.50 GiB）。按回执增量更新的最终runs账为60,906个文件、313,189,799,109 B logical；这是增量总账，不是最后一次完整远端重扫：

- R5 seed42 all-SWD-off：6 个 P 与 8 个 E 臂的普通 `resume.pt` 与同一步 `*_final_resume.pt` 模型张量重复。仅比较 P `model/ema` 与 E `model/disc`；未比较 optimizer/RNG 或 E `ema_shadows`。保留 final resume、EMA/online、JSON、评分与图像。
- R4.1：10 个已结束 P 臂的 step200/400 周期 resume 已被同臂 step500/600 `final_resume.pt` 取代。保留完整 final resume 状态、final/online/tail-SWA 权重、每臂四份 750 行评分、JSON、日志与报告。整体 R4 报告仍是 `PARTIAL_BLOCKED`。

第一轮只覆盖34个有逐项验证的路径；第二批又按回执移除了10个已完成R5低优先级终态resume，并清除了31个旧R6.1完全重复smoke初始化权重；没有对 `runs/v35_final`、原始图像、raw 输出、metrics、report、缓存目录、DiT 或 ShanShui 运行目录做批量删除。R5其余模型/EMA轨迹、实验记录、图像、配置、日志、状态均保留；只冻结了四个完整resume作为复测代表。R4和其他旧实验中的唯一训练权重、数据缓存、结果输出没有批量清理；任何后续候选都须有同组评分、终态状态及SHA/替代关系证据。

建议阅读顺序：先看[实验总览](EXPERIMENT_OVERVIEW.md)，再看这份总账、[R4.1结果报告](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5 scratch 分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)。checkpoint family 是大文件索引，不是删除名单；`checkpoint_cleanup_candidate_plan` 为清理前计划，已执行与未执行区分以最终 ledger 为准。
- [首两批逐文件清理台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv)：34条R5同step及R4周期resume。其余40条R5终态resume/R6.1 smoke路径见相邻机器回执。

## R5 终态 resume 精简

- 删除已结束 R5 seed42 矩阵的 P01/P05/P2500/P5000 与 E02/E03/E04/E06/E2000/E4000 共10个完整终态 resume；逐文件SHA、bytes、状态与动作见 [R5 retention receipt](../../backups/retest_r5_20261209/remote_cleanup_receipt.json)。
- 保留 P00（保守参照）、P04（高风格候选）、E00（基线）与 E01（学习率候选）完整终态 resume。四份先拉回 [本地复测备份](../../backups/retest_r5_20261209/manifest.json)，并在4090原位置保留；所有非resume EMA/online 权重、评分、原图、JSON、日志和 recipe/status/manifests 均未删。
- 此次释放9,599,044,646 B；不是删除研究臂，只移除可从配置、终态EMA/online权重和日志追溯的完整优化器/RNG恢复状态。若未来要重新训练该臂，必须从 step0 重跑。

## 更老的 R6.1 smoke 去重

- 清理范围限于 `runs/r6_1_zero_copy/R6.1_ZeroCopy_4090_seed42/arms/smoke_*/**/*_step0.pt`。31份待删文件逐一与保留副本SHA256、bytes相同；所有相关状态为`SMOKE`或`FAILED`，没有`RUNNING/STARTING/QUEUED` arm，且没有进程打开这些文件。
- 四个重复组分别保留一份：P111初始化、两个E111初始化种子组、E000初始化，共删31份、释放2,791,261,624 B。正式P111 step0、完整resume、所有smoke输出权重/日志/status与各run目录均保留。
- [逐文件R6.1去重回执](../../backups/retest_r5_20261209/older_r6_smoke_cleanup_receipt.json)记录删前SHA、bytes、保留副本和终态状态。
