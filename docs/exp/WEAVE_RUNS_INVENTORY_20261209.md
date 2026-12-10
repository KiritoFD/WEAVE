# 4090 WEAVE 运行总账与清理记录

> CSV 是**总账数据文件**，不是 Git 文档正文；通过引用本页查看说明与清理记录。交付文件SHA清单见 [delivery manifest](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv)。

更新时间：2026-12-09（北京时间）。清单来源为 4090 `/root/Workspace/WEAVE/runs`。CSV 保留文件相对路径，未解析 symlink 目录，避免把 adaptation release 指向的 canonical tree 重复计入。运行指标从 JSON 提取时保留 `source_json` 与 `json_pointer`；同一轮在 `eval.json`、`summary_arm.json`、report 中多次摘要的记录不会被当成独立实验数。

| 文件 | 内容 | 状态 |
|---|---|---|
| [全量研究总账CSV](WEAVE_RESEARCH_REGISTER_20261209.csv) | 175,106行原始研究总账（60,906文件库存行 + 114,200个JSON来源/pointer证据行），存放在同目录的`WEAVE_RESEARCH_REGISTER_20261209.csv`。规范化索引为70个curated families、213 run references、69 checkpoint references、367 evaluation workpoints及423 evidence refs；仍不等于unique experiments/runs。详见[索引](data/research_index.json)及[run](data/research_run_index.csv)、[checkpoint](data/research_checkpoint_index.csv)、[eval](data/research_eval_index.csv)、[evidence](data/research_evidence.csv)和[source coverage](data/research_source_coverage.csv)。 | 已生成 |
| [实验指标/状态来源表](WEAVE_EXPERIMENTS_20261209.csv) · [R4/R5筛选表](WEAVE_R4_R5_METRICS_20261209.csv) | 前者来自6,541个JSON；后者筛出R4/R5的13,040行，便于候选权重比较。重复report摘要通过source路径区分，不可直接当唯一实验数相加。 | 已生成 |
| [清理前全量 runs 文件账](WEAVE_RUNS_FILES_BEFORE_CLEANUP_20261209.csv) | 60,972 文件、355,605,860,747 B logical；原始扫描含相对路径、bytes、mtime、扩展名、实验目录、类别与初步处置建议；没有逐文件SHA。 | 清理前快照 |
| [最终 runs 文件增量账](WEAVE_RUNS_FILES_AFTER_CLEANUP_20261209.csv) | 60,906文件、313,189,799,109 B逻辑大小。首轮R5/R4完整inventory后，再按两个R5 final-resume与R6.1重复smoke回执扣减；不是最后一次完整远端扫描。无逐文件SHA列。 | 增量账，原始快照和逐项回执并存 |
| [Checkpoint 文件类别/分组摘要](WEAVE_CHECKPOINT_FAMILIES_20261209.csv) | 按 runs 一级实验目录汇总文件数和逻辑字节。 | 来源为清理前全量台账；不能单独用它判断删除 |
| [JSON 解析错误](WEAVE_RUNS_JSON_PARSE_ERRORS_20261209.json) | `v6/v2_diagnosis/cpu_bench.json` 是空文件，无法解析。 | 保留该异常，不推断其实验结果 |
| [清理前后交付文件哈希](WEAVE_AUDIT_DELIVERY_MANIFEST_20261209.csv) | 本地CSV、收据和摘要文件的逐文件SHA256与字节数。 | 已生成 |
| [Checkpoint 清理候选计划](WEAVE_CHECKPOINT_CLEANUP_CANDIDATES_20261209.csv) | 原始 R4 step200/400 候选清单。路径上的周期快照已删除；见最终清理 ledger/receipt。 | 历史计划，执行状态以 final cleanup ledger 为准 |
| [累计逐文件清理账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv) | 原34项R5/R4路径加本轮V28 34个中间EMA，共68项；V28记录bytes/step/path与另存receipt，没有对这些中间EMA做内容hash。 | 原子批次均有receipt |
| [第一批R5删除回执](WEAVE_CHECKPOINT_CLEANUP_R5_RECEIPT_20261209.json) / [R4删除回执](WEAVE_CHECKPOINT_CLEANUP_R4_RECEIPT_20261209.json) | 14个同step重复R5 resume和20个R4周期resume。第二批R5终态resume与R6.1旧smoke去重见下文回执。 | 已执行 |

## 总体数字

[原始来源总账](WEAVE_RESEARCH_REGISTER_20261209.csv) 保留175,106行，其中60,906行为文件库存、114,200行为JSON source/pointer证据。`reported_metric`记录可能是同一report多层摘要/逐目标指标，不将其当独立评测点；machine coverage为6,541个JSON path、5420个含selected fields source、1121个无提取字段source；0 source-path mismatch、0 duplicate(source_json,json_pointer)。这说明来源路径coverage完整于该注册表的JSON inventory，并不等于每个历史研究实验/评测协议均已恢复。V35/R6等专题family、run refs、checkpoints与eval workpoints另看规范化索引，避免把raw行数当实验数。R4/R5候选筛选行要回到source JSON/报告理解重复层级。

清理前原始inventory 60,972个文件 / 355,605,860,747 B；第一批后重新扫描60,947 / 325,580,105,379 B。12/09累计删除75项/42,416,062,058 B（R5/R4周期和终态resume、R6.1重复smoke）。12/10另有V28中间EMA删除34项/1,444,896,698 B；receipt为该批主证据，不从旧inventory机械扣算新总文件数或用`df`增量替代删除大小。初始及12/09最终增量账差42,416,061,638 B是原批次净变更，另有9个420 B cleanup-note文件。最终ledger 60,906文件 / 313,189,799,109 B仍为回执增量账，不是全量远端重扫。R5 scratch family跨清理阶段口径不同，不二次机械扣减：

- R5 seed42 all-SWD-off：6 个 P 与 8 个 E 臂的普通 `resume.pt` 与同一步 `*_final_resume.pt` 模型张量重复。仅比较 P `model/ema` 与 E `model/disc`；未比较 optimizer/RNG 或 E `ema_shadows`。保留 final resume、EMA/online、JSON、评分与图像。
- R4.1：10 个已结束 P 臂的 step200/400 周期 resume 已被同臂 step500/600 `final_resume.pt` 取代。保留完整 final resume 状态、final/online/tail-SWA 权重、每臂四份 750 行评分、JSON、日志与报告。整体 R4 报告仍是 `PARTIAL_BLOCKED`。

12/09各批仅移除有receipt的R5/R4 resume和重复smoke初始化；12/10另移除经审核的34个V28周期中间EMA。所有protected V35、图片、raw、metrics/report、cache、DiT、ShanShui、R5/P2A以及共享依赖未批删。V28同run terminal final、optimizer/RNG resume、最后周期EMA、results保留；中间EMA没有独立评分。receipt只证明原路径和执行动作，不应把替代weight解释为恢复原tensor。

建议阅读顺序：先看[实验总览](EXPERIMENT_OVERVIEW.md)，再看这份总账、[R4.1结果报告](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5 scratch 分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)。checkpoint family 是大文件索引，不是删除名单；`checkpoint_cleanup_candidate_plan` 为清理前计划，已执行与未执行区分以最终 ledger 为准。
- [累计逐文件清理台账](WEAVE_CHECKPOINT_CLEANUP_LEDGER_20261209.csv)：68条汇总路径记录（原34条R5/R4 + 新34条V28）；V28原始receipt在远端run tree及本地mirror中。

## R5 终态 resume 精简

- 删除已结束 R5 seed42 矩阵的 P01/P05/P2500/P5000 与 E02/E03/E04/E06/E2000/E4000 共10个完整终态 resume；逐文件SHA、bytes、状态与动作见 [R5 retention receipt](../../backups/retest_r5_20261209/remote_cleanup_receipt.json)。
- 保留 P00（保守参照）、P04（高风格候选）、E00（基线）与 E01（学习率候选）完整终态 resume。四份先拉回 [本地复测备份](../../backups/retest_r5_20261209/manifest.json)，并在4090原位置保留；所有非resume EMA/online 权重、评分、原图、JSON、日志和 recipe/status/manifests 均未删。
- 此次释放9,599,044,646 B；不是删除研究臂，只移除可从配置、终态EMA/online权重和日志追溯的完整优化器/RNG恢复状态。若未来要重新训练该臂，必须从 step0 重跑。

## 更老的 R6.1 smoke 去重

- 清理范围限于 `runs/r6_1_zero_copy/R6.1_ZeroCopy_4090_seed42/arms/smoke_*/**/*_step0.pt`。31份待删文件逐一与保留副本SHA256、bytes相同；所有相关状态为`SMOKE`或`FAILED`，没有`RUNNING/STARTING/QUEUED` arm，且没有进程打开这些文件。
- 四个重复组分别保留一份：P111初始化、两个E111初始化种子组、E000初始化，共删31份、释放2,791,261,624 B。正式P111 step0、完整resume、所有smoke输出权重/日志/status与各run目录均保留。
- [逐文件R6.1去重回执](../../backups/retest_r5_20261209/older_r6_smoke_cleanup_receipt.json)记录删前SHA、bytes、保留副本和终态状态。


## 清理范围附录

- R5第二批删除receipt与R6.1旧smoke删除receipt保存在本机`backups/retest_r5_20261209/`并由清理进度页引用。四份保留R5完整resume本地副本和V35 payload属于已存在未跟踪备份；不加入Git，不重复传输。
- R6.1 另一个正式P111 step0相同哈希smoke副本暂保留，因为正式arm历史`status.json`仍显示`RUNNING`；ShanShui两个4.35GB缓存同sha也因实际消费者不清而保留。不得由哈希相同推断可以删活动/冻结资产。


## 旧资产清理补充账

- 本轮新增删除限于已结束V28 run的34个中间EMA；没有删数据集。早期R6.1正式P111仍因status不明而保留，ShanShui两个约4.35GB cache虽有同SHA仍因消费者未清而保留。
- 新增唯一旧archive清理：清理前同SHA哈希`889a8daa56c1ba032748fa837df77a0b2b66d1823209c752b02059f907868faa`、每份2721 B，内容三处相同baseline feasibility template。保留`docs/archive/cleanup_20261118/docs/baseline/OmniStyle/README_REPRO.md`；删除无路径反向引用、nlink=1、非tracked的SMS和StyleSSP两份，共5442 B。逐项执行回执位于[docmap_archive.json](./_consolidation/docmap_archive.json)。此项小于许多候选；其余archive/外部/ignored/唯一记录未批量删除。
