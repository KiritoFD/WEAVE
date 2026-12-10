# WEAVE研究收尾进度与验收

更新时间：2026-12-10（北京）。唯一执行计划和owner登记见[PLAN.md](./_consolidation/PLAN.md)与[PROGRESS.md](./_consolidation/PROGRESS.md)。本页取代过时的12-09 storage报告“当前状态”措辞；历史磁盘快照和既有删除回执保留原日期/单位。4090按已核查的非冻结旧run逐文件清理34个V28中间EMA，逻辑大小1,444,896,698 B、分配块1,445,003,264 B；逐项receipt位于4090 `runs/v28_unified/v28_periodic_ema_cleanup_receipt_20261210.jsonl`并下载镜像至 `.work/weave_consolidation/`。同组terminal final、完整resume（含optimizer/RNG）、最后周期EMA、run状态、results与评测记录均保留；这些中间EMA本身没有独立评分，未将run末端指标归因给它们。Workspace `df`可用空间同期+1,444,978,688 B，主机并行活动可能影响差值，按文件逻辑、分配块、挂载变化分开报告。3060 的37项有源码对应`.pyc`缓存/849,592 B及24项旧格式V25孤儿缓存/20,292,696 B均已删除，V25执行回执见下文；不再把24项列为待删候选。已完成同SHA文本2份/5,442 B、重复source CSV 24,845,742 B及3份active Markdown合并；后者净减2,043 B。固定提交树范围与当前共享工作树分开计数。

## 研究索引与范围

复用现有175,106行研究总账，没有重新读取总账或扫描冻结运行目录。来源层核对结果为60,906份文件记录、114,200个JSON source/pointer记录；6541份JSON inventory中5420份含抽取字段、1121份无选取字段。0个 source-path unmatched、0个重复source+pointer组合。文件/JSON pointer/EMA/arm数均不直接等于unique实验数。

规范化source rows已复核为175,106行＝60,906 inventory +114,200 source/pointer，6,541 JSON源、无duplicate source+pointer组合。结构化源在[规范化索引](data/research_index.json)拆分为70个curated experiment-family bundles、213条run references、69条checkpoint references、367个评估工作点references、423条证据references与174条curated-source references；协议声明候选组163个。run activity references分为reported_training_attributes 75、reported_training_context_unverified 44、unknown_activity 76、inference_or_measurement_only 13、failed/planned 5。训练身份与执行状态仍有未知；这些计数不代表unique experiment或training run。170条非推理且非failed/planned的run references缺seed或init。Checkpoint按自身路径与4090 inventory分类：47无路径、15仅旧4090 inventory snapshot可见、3未出现在该snapshot、2本机路径存在、1外部/冻结路径、1为manifest引用而非checkpoint文件；snapshot不证明当前远端文件仍存在，S10别名按包SHA合并。总账不能称为69个当前checkpoint文件。机器表包括[experiment bundles](data/research_experiments.json)、[run references](data/research_run_index.csv)、[checkpoint references](data/research_checkpoint_index.csv)、[evaluation workpoints](data/research_eval_index.csv)、[evidence references](data/research_evidence.csv)、[curated source refs](data/research_curated_sources.csv)、[JSON source coverage](data/research_source_coverage.csv)和[有限20项旧示例](data/experiment_index.json)。

涵盖early V0–V18、conditioning/Q32、E/P、双核/A3/Pool C、decoder、R4/R5-scratch/R6训练动力学、One-shot/F1、ShanShui与新域、统计/基线/效率主题；逐专题结构化证据在`docs/exp/_consolidation/shards/`。五份`early-research/1111/weave`本地文档是忽略的二手考古摘要，不是原始run包。现已把W02 `target_hf_subband_scratch_5ep`四项报告指标、W01旧`repro_paper`合同与2026-11-04修正门槛、W03 A4结束/no-eval状态，以及W34 16条phase-space run的报告级日期/epoch/cost/terminal状态纳入结构化分片；新增内容不提升为primary或verified unique runs。主要不可恢复项仍包括V4–V11原始run和逐臂指标、部分V15–V18训练seed/manifest、冻结/ignored V35原始报告、R6.3无执行证据，以及部分ShanShui config不在HEAD。4090已生成新域共13,500张图片，但完整图像/features/checkpoint交付包尚未在本地逐文件验收。专题主张没有据缺失数据补造。

P0单次文件metadata census及来源覆盖为[清单](data/source_inventory.csv)、[baseline](../../.work/weave_consolidation/baseline.json)；source路径专题标签仅表示调度路由。4090首次远端保护快照为12/09；本次只读复核2026-12-10 02:18 +08，Workspace NVMe可用600,203,968,512 B（84%使用），root overlay可用61,001,342,976 B（97%使用）。`WEAVE/runs`当前目录逻辑大小316,629,807,104 B，含V35 final 161,842,515,968 B、R5 scratch 18,543,132,672 B、R4 17,356,382,208 B、V28 13,331,902,464 B。现存DiT服务PID2395249仍监听7860；tmux仍含DiT、隧道和adapt retrieval/delivery任务。另见独立`/root/Workspace/WEAVE_24H_20261210/release` validate-only Python PID3216381，使用CUDA 0；所有服务/队列均未停止、覆盖或争用。NVMe一层目录分布仍沿用12/09快照，不能由差值推算其他项目占用；详细当次状态在 `.work/weave_consolidation/remote_guard.json`。

## 正式成果与数值边界

- **Production**为V35 Final：E 11.13M/2800 update/EMA .994，P C2 44.54M/3500 update/EMA .996，S10B 10.66M。P物理micro历史值未知。唯一配方见[docs/training/V35_PRODUCTION.md](../training/V35_PRODUCTION.md)；资产依赖/获取/重建边界见[ASSETS_AND_REBUILD.md](../training/ASSETS_AND_REBUILD.md)。
- **Best observed**是R6.1 seed42单seed开发矩阵中metric/workpoint特定的候选，不构成一套替代production的联合最佳 recipe；Patch-SWD设置和EMA/工作点不同。
- **Recommended next**是独立seed、预注册source holdout、固定预算和完整状态报告建议；没有新训练或评测执行。
- Test750定义为Cross600+Same150。Style强分类、Same150和内容保留各自解释，不把Top-1当整体质量。
- P1相同任务/冻结P的` s=1`起点实验：source/chroma/E/E+A3 Top-1为10.17/17.17/66.17/69.00%；E vs chroma +49.00pp、源簇CI[45.50,52.33]pp，同时DINO-C−.2033、LPIPS+.1907。A3在E草稿上+2.83pp、CI[.67,5.00]pp，DINO-S+.0086 CI[.0066,.0104]。这是起点路径控制，不是等内容优势。
- Stiefel Q32在V32的灰度ConvNeXt表示probe将Gram五类识别91.33%压至20.67%（chance20%），空间probe仍76.33%。只支持所测Gram统计抑制。
- P9b同P8 latent decoder swap下，S10B相对SD-VAE decoder在Cross600 Top-1 `s=.85/1/1.50`分别+7.33/+12.17/+8.33pp；`s=1` DINO-C−.01123、DINO-S+.00332、LPIPS−.00149。decoder参数49.49→10.66M；3.43×为4090 decoder-module timing而非系统端到端。
- RTX3060 final_v2 compile_ps warm resident RGB-to-RGB仅E λ=.75、P s=.72完整750任务通过非劣门，B1 P50分别169.72→112.44ms（1.51×）及357.08→227.83ms（1.57×）；编译/加载时间未计、只测试两点。V35六名义积分步实际7个P四路调用=28条件等价P evaluation +1 E=29 NFE。

## 文档与清理进展

### 3060 本轮实际执行（2026-12-10 15:00–17:00 北京时间）

本轮在 `I:\Latent_Style\WEAVE` 上完成了逐文件校验后删除或压缩，确认的逻辑删除量为 **9,197,912,525 B**；各批回执记录的 I 盘可用空间增量合计 **9,212,834,560 B**。保留了 R5/P2A、生产权重、训练依赖、完整评测结果、已验收备份 junction 以及其他项目。具体执行批次如下：

- 删除 27 个历史周期 checkpoint（`blog_sbflow` 五组与 V15 S1–S6 中间步），逻辑 **7,383,652,833 B**；terminal/final、评测目录和指标账保留。
- 删除两处编译缓存和 4 个过期 `.stage1-part`，逻辑 **180,941,622 B**；正式 V36 cache/checkpoint 未动。
- 删除部署 bundle 的 9 个完全同 SHA 副本（**522,193,733 B**）与 V36 stage1 transfer 的 2 个完全同 SHA 权重副本（**369,326,196 B**）。
- 删除 V8 `L0.r25` 的 750 张完全重复 PNG（**328,583,779 B**）、V15 `eval_measure` 的 750 张完全重复 PNG（**304,444,722 B**）、V4 的 260 张完全重复 PNG（**88,476,944 B**），对应 `eval.json`、`features.pt`、指标 CSV 和规范图库保留。
- 删除 V25 24 个旧格式裸名缓存（**20,292,696 B**）；role-prefixed cache、训练 latent 和其他 V25 缓存保留。
- V22 的 150 个重复 PNG 路径改为 NTFS hardlink，保留两个图库路径；逻辑重复 **61,495,154 B**，实际释放 **0 B**。
- V16 `B_adapter` 与 `B_base` 各 750 tasks/94 batches 改为内嵌 `rgb_png_v1` payload；任务 ID 顺序、RGB 解码和 `z_final` 均逐 batch 校验通过，合计实测释放 **555,544,576 B**。其余 V16 raw arm 未动。

本机已镜像逐批回执到 `.work/weave_consolidation/3060_receipts/`，包含删除文件、SHA/替代项、前后余量和 V16 转换记录。归档迁移另行记账：E 盘回执记录 `I:\cleave_r6_3060`、旧训练备份、`I:\WEAVE`、`paper_evidence_r3`、`v23`、`v15` 与 `v24` 共 **109,591,341,751 B**；N 盘回执记录 `blog_sbflow`、`v8`、`v25`、`v4`、`v17` 共 **37,455,239,257 B**。合计 **147,046,581,008 B** 的源资产先复制到 HDD，并按文件数/字节校验后移除；它们是归档迁移，不计入上面的清理删除量。归档回执为 `E:\WEAVE_COLD_ARCHIVE_20261210\migration_receipt_20261210.jsonl` 与 `N:\WEAVE_COLD_ARCHIVE_20261210\migration_receipt_20261210.jsonl`，本机镜像在 `.work/weave_consolidation/3060_receipts/`。嵌套备份 junction 被 `/XJ` 跳过；V35 本地验收备份 junction 仍指向 `F:\WEAVE\backups\training_v35_20261210`。最终 live 查询（2026-12-10 17时后）I 盘总量 **480,461,713,408 B**、已用 **267,496,730,624 B**、可用 **212,964,982,784 B**；E/N 盘归档均留在 HDD。归档完成后无 Robocopy 进程。

`README.md`已改成77行，凝练6项科学发现并链接权威证据；docs/README仍为全局职责导航。架构/模型文档合并7份重复页，源字节减6,294；方法/理论合并4份重复页，净减7,144字节；训练V35单一配方已并入commands/resume/Production vs candidate并删除`system/TRAINING_RECIPE.md`和`reproduction/TRAINING.md`两份正文，`BEST_RECIPES.md`缩为配方索引。方法、模型、训练入口、实验总览/台账均删除重复职责，不搬archive树。

固定Git树口径与工作树终态分列。收尾文件已提交至本地`72e528d7`及后续进度台账`df76c2d3`，均未push。起始A4 census为837 docs/511,354,987 B、158 Markdown/1,708,897 B（active/archive为129/29；旧128/30统计将`docs/archive/README.md`错列入archive）。截至`bafeba21`并排除12项adapt-baseline新增后为848 docs/492,418,035 B、145 Markdown/1,685,397 B；截至`a413d599`为848 docs/492,417,810 B、145 Markdown/1,685,172 B。相对A4固定提交快照少13篇Markdown/23,725 B。最终工作树metadata snapshot（UTC 2026-12-10 02:24:12，HEAD `092f525a`）共享树为863 docs/496,984,490 B、144 Markdown/1,683,454 B；本任务scope排除12项adapt-baseline、6项Qwen新增及其他线程文件后为845 docs/494,047,017 B、142 Markdown/1,668,653 B；稳定scope再排除3份进度页后为842 docs/494,012,274 B、139 Markdown/1,633,910 B。active/archive分别为本任务scope 113/29、稳定scope 110/29。相对A4稳定scope减少16篇Markdown/74,987 B；结构化记录在这期间增加，故不以全docs字节下降作为瘦身指标。tracked Markdown与ignored archive分项报告；archive沿用回执为1119→1117份、净减5,442 B，没有整树搬迁。

ignored archive不在Git HEAD：初始工作树inventory 1,119份/8,117,684 B，当前1,117份/8,112,242 B（净减2份/5,442 B），其中约1,087份/7,792,043 B仍为ignored/local-only。删除的是旧cleanup mirror里SHA相同、nlink=1、无路径引用的baseline feasibility template副本，保留一份。完整archive最初19个SHA重复簇（20份excess、158,205 B理论上限）；其余外部scope、node_modules和unique历史材料保留。tracked docs所有文件字节因新增结构化证据/coverage表增加；因此文档瘦身按tracked Markdown数与字节及ignored archive单独报告，不以丢弃source evidence强行压低整棵docs字节。

4090服务初始保护快照采于12/10 05:43 +08；最终只读快照10:30 +08：Workspace NVMe可用573,549,568,000 B，root overlay可用58,112,212,992 B；DiT `/config`仍HTTP 200，DiT/隧道/adapt retrieval/delivery sessions仍在，RTX4090利用率0%、使用2619/24564 MiB。独立`WEAVE_24H`validate-only进程未碰。空间读数间存在主机活动，不归因于本任务。V28删除批次时间07:58:02 +08；receipt中的Workspace同挂载`df`于删前/后可用空间是572,498,997,248/573,943,975,936 B（+1,444,978,688 B），删项逻辑字节1,444,896,698 B、分配块1,445,003,264 B。期间主机其它I/O可能影响可用空间差异；删除量以逐项receipt为准，不用df差反推文件量。root overlay未因本次Workspace操作主张有释放。

以下为2026-12-10 02:18–02:19 +08 的**历史只读容量快照**，不是清理/归档后的当前值。该时点 I 盘总量480,461,713,408 B、可用25,469,816,832 B；WEAVE约181,061,889,939 B/348,007文件，其中runs 128,216,217,819 B、datasets 31,038,697,952 B。未发现WEAVE训练、tmux或WSL；caption viewer属于其他项目并受保护。该时点的`I:\Latent_Style\WEAVE_TRAINING_BACKUP_20261209`约15,237,009,142 B，与本机已验收manifest不符（按路径/大小仅1,317项完全匹配，5,074项大小不符，722项缺失，另多48,941项）。该旧目录之后已复制到`E:\WEAVE_COLD_ARCHIVE_20261210\WEAVE_TRAINING_BACKUP_20261209`并从I盘移除；它仍与验收manifest不匹配，**不计为有效备份**。

同一时点检查后，WEAVE根`__pycache__`下37个有源码对应的`.pyc`已按逐项manifest删除，共849,592 B；两个无源码缓存排除。重要本机资产已打包为10,194,230,109 B无压缩ZIP并传输到`F:\WEAVE\backups\training_v35_20261210.zip`，远端SHA与本机一致（`fd057f8199f6351d651941d2502726bc3555226810c63036787f78a2510ff94f`）。后以Python ZIP标准库提取至`F:\WEAVE\backups\training_v35_20261210`，CRC及本机已有逐文件manifest路径/大小/SHA验证全部通过：7,113 payload文件+6 resume/manifest/receipt条目=7,119项，校验字节10,189,586,679 B；receipt同时写入HDD目标和I盘WEAVE `.maintenance`。`I:\Latent_Style\WEAVE\backups\training_v35_20261210`junction仍指向该F盘归档目录，当前保护目标为`F:\WEAVE\backups\training_v35_20261210`。历史快照的I盘25,466,814,464 B余量与F盘传输ZIP释放10,194,230,109 B，不代表迁移完成后的余量；最终盘符余量见本节上方的现场读数。

## 验证、清理回执与边界

- `python -m py_compile src/research_assets/ledger/normalize.py`及复用已缓存source register的canonical JSON/CSV生成通过；175,106行来源总账未修改。当前索引70 families、213 run refs、69 checkpoint refs、367 eval workpoints、423 evidence refs、174 curated sources；activity 75/44/76/13/5，170条run references缺seed或init。unique training-run数未知。1,911个嵌套evidence引用实例对应423个ID，path/pointer/register状态现与扁平CSV全部一致；174条curated source引用键和值与regeneration前保持一致。checkpoint只从自身路径与旧4090 inventory分类，不从实验报告继承存在状态；S10 alias聚为单一包实体。
- 独立gate复核174条curated source CSV：与规范化前的引用键和local_status一致；相对Git HEAD旧快照有89条status分类差异，不推断路径当前存在/缺失。详细对照见`.work/weave_consolidation/final_readonly_gate.json`。
- 有界pointer复核覆盖13条记录、9个tracked-local文件、34个显式表达式；其中8条记录的全部表达式解析成功，另5条记录共含7个未解析表达式。索引仅重标这8条完整通过的引用；原189条候选中其余181条仍未验证。另一次越界指针访问尝试为只读且已中止；无写入、哈希或资产修改，其直接路径计数作废。
- 34个已删除V28 EMA inode在receipt中独立/nlink=1，沿WEAVE Workspace其他路径按文件名查重未命中；ext4底层块设备在容器内不可访问，不能确认allocated extent是否仍留存或做undelete。未发现snapshot/undelete tool可用线索；无restore尝试。原始数据能否由文件系统管理员块级取证恢复未知；其他EMA/final/resume不是等价原件。
- 规范化JSON/CSV加载、生成器编译、任务范围`git diff --check`及最终`tests/test_markdown_links.py`通过（1项）。Ledger从A4版本18,894 B增至最终32,335 B（净增13,441 B，恢复完整历史科学脉络并补充机器证据导航）；最终保留一份V4–V18问题表和一张15项组件主表，重复组件数据已集中。一次独立子代理的pointer检查误试打开可能指向冻结/远端runs的路径，已立即中断；无写入/哈希/修改，其direct-resolve统计作废，详见唯一进度页。
- Git范围清单固定commit统计见上；终态元数据详见[git_scope_audit_current.json](../../.work/weave_consolidation/git_scope_audit_current.json)。当前统计剔除12项parallel adapt-baseline、6项后续Qwen新增与其他线程文件；共享训练代码/当前Qwen队列及其它线程差异均不属于本任务提交范围。未使用旧HEAD的820 docs/142 Markdown snapshot冒充最终统计。

## 4090存储基线（2026-12-09历史快照）

以下是旧存储交付报告唯一的树级磁盘快照，保留其采样日期与单位，不作当前空间读数：

| 挂载/目录 | 2026-12-09历史统计 | 边界 |
|---|---:|---|
| Workspace NVMe `/root/Workspace` | 总量3,779,302,944,768 B；初次已用3,264,286,892,032 B、可用322,961,481,728 B（91%） | 与root overlay不同挂载 |
| root overlay `/` | 总量1,888,578,551,808 B；初次已用1,728,240,951,296 B、可用64,327,503,872 B（97%） | 清理Workspace runs不会直接释放此overlay |
| 后续df快照 | Workspace可用326,132,207,616 B；overlay可用64,277,676,032 B | 期间仍有传输/运行，非单次删除净效果 |
| Workspace `du` 可见目录树 | 约1,848.4 GB，其中canonical WEAVE约335.0 GB、WEAVE之外约1,513.3 GB | NVMe整体已用与这次树统计相差约1.416 TB；未经全盘归属扫描，不能分摊至其他项目 |

该次Workspace目录snapshot列出的较大目录为：`xy` 722.7 GB、`WEAVE_r63_online_20261204` 108.5 GB、`WEAVE_r61_b128_e96_20261202_101929` 92.6 GB、`WEAVE_r61_e101_resume_20261203_0400` 71.8 GB、`WEAVE_r4_day_20261130_0210` 55.4 GB、`WEAVE_ABLATION_SMALL_BATCH_P_V4_20261208` 54.2 GB、`WEAVE_VAE` 51.2 GB、`models`/`DiT` 49.1/47.6 GB、`BACKUP_v68_base` 41.4 GB、`WEAVE_ADAPT_R5`/`WEAVE_ADAPT_P2A` 36.8/14.9 GB。这是路径及体积快照，不能推断项目实际所有权、工作区外占用或可清理性。

旧 `WEAVE/runs` inventory 的三阶段口径也仅作历史增量账：清理前60,972文件/355,605,860,747 B；第一批后60,947文件/325,580,105,379 B；再按回执扣除第二批R5终态resume与R6.1 smoke重复后为60,906文件/313,189,799,109 B。旧实验口径（排除V35 final、R4 tuning、R5 scratch）约115.46 GB，其中inventory分类的checkpoint候选约29.28 GB，不等于安全释放量。累计75项历史resume/smoke文件逻辑删除42,416,062,058 B；runs树按初末logical ledger计算净少42,416,061,638 B，差额是9个420 B cleanup-note文件。同期df可用空间只增加约3.17 GB，且有其他运行/传输活动，故逻辑字节不能当成磁盘净释放。旧inventory字段及回执见[运行清理库存](WEAVE_RUNS_INVENTORY_20261209.md)。

该日期的4090 CSD-ViT-L referee 权重为2,438,228,893 B，CPU mmap核对297个weight keys通过；此为当日资产证据，不代替当前runtime状态检查。完整新域图像/features/checkpoint分块包当时仍未全部回收到本机，详见[新域结果](../ablation/ADAPT4090_RESULTS_20261209.md)。

### 历史交付核验（2026-12-05，非本轮重跑）

被合并的旧审计页曾记录：当时抽取的42份活动正文共315个相对Markdown链接无缺失；机器索引7主题/20个代表实验、55条证据路径通过结构检查；V35 E/P配置 `--check` 返回 `READY`，但这不代表复训或GPU验收。该日期审计还记录了当时六页PDF、24页可编辑演示、Pareto图和资产清单的交付状态。这些是2026-12-05历史范围，不等价于今天全仓链接/资产重验。报告独有的这组事实和范围已保留于本页；重复的生产状态、核心科学发现与当前配方以本页及README/实验台账为准。
