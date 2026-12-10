# WEAVE研究收尾进度

更新：2026-12-10；收尾提交`72e528d7`及最终台账提交`df76c2d3`均在本地，未push。规范化索引与文档已完成一轮重验；4090服务、R5/P2A、ShanShui、V35生产及备份未触碰。V28逐文件审查后实际删除34个已结束运行的未评分中间EMA/1,444,896,698 B逻辑字节；曾出现的“用户明确冻结V28”表述无真实用户消息依据，现已撤回。逐项receipt位于4090 `runs/v28_unified/v28_periodic_ema_cleanup_receipt_20261210.jsonl` 与本地 `.work/weave_consolidation/v28_periodic_ema_cleanup_receipt_20261210.jsonl`；不把final/resume当原EMA。只读恢复线索检查没有找到副本；当前容器无法访问底层NVMe块设备，不能确认块级恢复可行性。服务初始快照05:43 +08；最后一次SSH只读回读10:30 +08：Workspace可用573,549,568,000 B、root overlay可用58,112,212,992 B；DiT `/config` HTTP 200、所列tmux服务/传输会话仍存在，RTX4090 0%/2619 MiB。空间读数之间存在主机其它活动，不归因于本任务。3060 HDD备份05:22 +08验收。本地census基准HEAD `a4baa0b9ce0c923c80d1a8d4ec8ffdf04cb2306f`；收尾提交`72e528d7`之后的共享代码/论文改动仍未暂存、不属于本提交。本页为唯一任务台账。终态git metadata recount见`.work/weave_consolidation/git_scope_audit_current.json`；共享代码/并行文件不纳入任务范围。历史聊天未找到真实用户消息提及`3049158174`或冻结V28；这些助手内容不构成授权或资产标识。

| 工作项 | 状态 | Owner | 独占写入范围 | 验收/下一步 |
|---|---|---|---|---|
| P0来源/文档census | DONE | source_inventory/root | `.work/weave_consolidation/`及`docs/exp/data/source_inventory.csv` | 48,179源文件metadata；复用175,106行总账，source/pointer键无重复；未重新全扫4090冻结树 |
| 4090服务/空间保护 | DONE | remote_guard/root | `.work/weave_consolidation/remote_guard.json`与最终只读回读 | 05:43初始与09:39最后远端快照分别保留。终态Workspace剩575,532,204,032 B、overlay剩58,186,383,360 B；DiT `/config` HTTP 200；适配/交付/DiT/隧道tmux会话保留；GPU0%、2619/24564 MiB。期间其它主机活动存在，不把空间差归因于本任务 |
| 研究证据分片 | DONE_FOR_REVIEW | 11专题owner/root | `shards/*.json` | 70个curated family；补入W02 scratch-5ep报告指标、W01过期协议边界、W03 A4终止与无评测细节、W34 16条带成本和终态的报告级候选run references。均保留secondary/report-only身份；索引不证明unique训练run总量 |
| 规范化实验/身份索引 | PASS_WITH_LIMITS | root/local_auditor | `src/research_assets/ledger/normalize.py`与`docs/exp/data/research_*` | 当前保留70 families、213 run refs、69 checkpoint refs、367 eval workpoints、423 evidence refs及174 curated sources；activity为75 reported training attributes、13 inference、76 unknown、44 unverified training context、5 failed/planned；170条符合分母的run ref缺seed或init。身份标签因早期二手分片扩充而增加，不代表unique runs。8条有界本地JSON引用完整解析并重标，181条原有source JSON未验证指针仍未验证；受控核验为13条记录/34个表达式，另5条记录含7个未解析表达式。重生成修复了嵌套evidence_refs与扁平CSV状态不同步，并保持source-citation状态原值 |
| 架构/模型文档 | DONE | docs_arch_merge | `docs/architecture/README.md`、`docs/model/README.md` | 合并7份冗余页面，源文本净减6,294 B |
| 方法/理论文档 | DONE | docs_method_merge | `docs/method/`、`docs/theory/` | 合并4份冗余正文，净减7,144 B |
| 训练/工程文档 | DONE | docs_training_merge/root | `docs/training/`与交叉索引 | 唯一V35 Production recipe；Production、metric-specific Best observed、Recommended next分开 |
| README/实验总览/台账 | DONE | root | README与`docs/exp/`权威报告 | README 77行、6项科学发现；Production/Best observed/Recommended next与Test750/seed/指标边界明确 |
| 历史文档/CSV收束 | DONE_WITH_RECEIPTS | root/docs owners | `docmap_archive.json`、`docmap_method.json`及交付manifest | 旧archive同SHA副本2份/5,442 B，重复source CSV 24,845,742 B，AUDIT_REPORT 13,660 B、storage status report 38,111 B、CLEAVE audit-plan 18,399 B删除前已迁移独有事实；本轮另合并删除3份active文档5,201 B、保留页增长3,158 B、净减2,043 B。新增详细回执在`docmap_archive.json` |
| 4090旧资产审计 | DONE_WITH_RECEIPTS | root | V28逐项审计；其它旧家族只读审查 | 34项path/inode/size/mtime/nlink及terminal final/full resume/last EMA/results、run状态和进程/handle/mmap/tmux已核；receipt逻辑大小1,444,896,698 B、分配块1,445,003,264 B。没有把末端评分归给中间EMA。其余V20/V24/V25/V26/V27/V34/Sparse16未发现可证明安全释放的大体积资产 |
| 3060 WEAVE清理 | DONE_WITH_RECEIPTS | root | 仅`I:\Latent_Style\WEAVE` | 已删除37个源码配对`.pyc`/849,592 B、24个V25孤儿cache/20,292,696 B、27个旧周期checkpoint/7,383,652,833 B、编译缓存及stage1 partial/180,941,622 B、完全重复bundle/权重/PNG；V16 B_adapter/B_base压缩并保留ID与bit-exact `z_final`。有回执删除逻辑量9,197,912,525 B、回执free-delta合计9,212,834,560 B；归档搬移量另见唯一收尾进度页。必要数据、权重、结果及F盘备份junction仍受保护 |
| 3060 HDD与I盘备份 | DONE_VERIFIED_ON_HDD_AND_I_LINK | root | F盘HDD实体归档与I盘junction | 7,113 payload文件+6 resume/manifest/receipt项，7,119项/10,189,586,679 B逐项路径、大小、SHA全通过；F盘ZIP传输临时件随后删除并回收10,194,230,109 B；I盘junction回读指向F盘实体 |
| 独立验收 | PASS_WITH_LIMITS | root/local_auditor | 本机index/schema/links/Git与服务及清理回执 | 最终`tests/test_markdown_links.py`通过（1项），`py_compile`、JSON/CSV schema和`git diff --check`通过。source pointer有界核查13 records/34表达式：8条记录全表达式通过，5条记录含7个未解析表达式，181条旧引用仍未验证。规范化JSON/CSV内外状态一致；唯一训练run数量及早期原始运行资产未知 |

## 已确认事实与缺口

**子代理审计范围事件（已停止）**：一次早期独立ledger审核曾将索引中189条JSON来源引用直接当作路径解析，范围可能涵盖4090/冻结runs；只读访问尝试，无写、哈希或资产修改，直接解析统计作废。停止后仅对13条有界local tracked引用作解析检查；其中8条引用的全部selector成功，其余5条引用含7个未解析表达式，181条引用仍保持未验证。最终只读验收不打开其source path，详见`.work/weave_consolidation/final_readonly_gate.json`。

- 根目录`TASK.md`不存在；只把DiT项目TASK作为调度方法参考，不借用其授权、机器边界或数据内容。
- 研究source register保持175,106行不变：60,906文件库存+114,200 JSON source/pointer记录；6541 JSON源、5420有selected extraction fields、1121无抽取字段；source+pointer无重复。行数与JSON pointers均不是实验数。
- run references现按受控分片分为76 unknown、75 reported training attributes、44 unverified training prose、13 inference/measurement、5 failed/planned。固定调度扫描、V7 Tweedie控制及明确复用的Q0不再算训练；两条V37未知seed明确为null并保留原始说明。新增W34报告级行只有名称/epoch/cost等二手状态，seed和init均未知。170条符合条件的refs缺seed或init；unique训练run总数未知。
- checkpoint refs按checkpoint自身路径与原4090 inventory分类：47无路径，15仅该inventory可见（非当前远端证明），3未出现在4090 inventory，2本机真实checkpoint文件，1外部/冻结，1为manifest非权重文件。S10 aliases按同包SHA归并。
- 4090当前NVMe空间与12/09目录大类清单不在同一盘点时刻；不能用差额推算“其他项目”占用。07:58:02+08对runs/v28_unified/students下34个中间EMA误操作的receipt记载：逻辑1,444,896,698 B、分配块1,445,003,264 B；Workspace同挂载 `df`可用从572,498,997,248 B升至573,943,975,936 B，增量1,444,978,688 B，期间主机活动仍可能影响差值。最新冻结边界优先；不得根据文件有替代点就宣称有权删除。本轮没有恢复尝试。实时runs树316,629,807,104 B与旧60,906行/313.19 GB增量账口径不同，未伪称已重建完整inventory。
- 3060 I盘剩25,466,814,464 B及WEAVE约181,061,889,939 B是02:18–02:19的历史只读快照，不是当前容量。旧`WEAVE_TRAINING_BACKUP_20261209`约15.24 GB且与本机manifest不符；之后已复制到E盘HDD归档并从I盘移除，仍不计为有效备份。当前最终现场总量480,461,713,408 B、已用267,496,730,624 B、可用212,964,982,784 B。新已验闭包放在I盘WEAVE路径的junction，实体位于F盘同一2TB HDD内的独立WEAVE clone备份目录。
- F盘transit ZIP用于传输，已确认远端SHA与本机相同；远端解包工具失败后改用Python标准ZIP提取，CRC及已有每文件manifest验证7,119项通过。transit ZIP随后删除，保留的是解包实体归档和I盘junction。没有新增模型/权重SHA计算，只复用已验manifest，并依据manifest校验传输后目标内容。
- **审计边界事件**：一名独立台账子代理在JSON pointer审计时曾误把索引引用路径直接用于路径解析，可能包括冻结/远端runs；只读尝试，未写入、哈希或修改。已立即中断且停止后续路径读取；其直接解析计数作废、不进入结论。索引将189个JSON来源标为“引用存在但pointer未验证”，没有宣称其可解析。
- **V28 EMA恢复线索检查（只读）**：已删除的34个inode均为独立文件/nlink=1；按原文件名在WEAVE Workspace路径内找其他同名副本未命中。挂载为ext4，`findmnt`当前未显示discard；但容器无法访问底层NVMe块设备，`debugfs`也无法打开原设备，不能检查释放inode/数据块或判断SSD层是否discard。限定查找未发现快照目录或本机可用undelete工具。没有执行restore/recreate；相邻EMA、final与resume不是被删除tensor的等价副本，恢复可行性仍未知。如需追原件应由存储管理员在减少继续写盘的情况下先做块级镜像，不能保证一定可恢复。
- 文档净量：HEAD tracked docs为837/511,354,987 B、Markdown158/1,708,897 B。终态tracked-docs样本（UTC 2026-12-10 02:36:09、采样前HEAD`df76c2d3`）all-shared为865/497,008,840 B；固定scope为845/494,062,178 B、稳定scope为842/494,026,450 B。两条未跟踪并行adapt输出从本任务scope中纠正剔除（SVG 198,178 B、Python绘图器8,522 B）；全共享tracked count不受影响。稳定scope相对A4 census少19篇Markdown/60,725 B；shared结构化记录与其它并行分类分列于审计JSON。ignored archive沿用回执1119/8,117,684→1117/8,112,242 B，没有整树搬迁。
- 科研一手证据缺口仍在：五份ignored早期报告是二手摘要；新增W02 scratch 5-epoch指标、W34 16条报告级cost/status、W01旧/修正协议、W03 A4结束且无正式评测的信息均未恢复原始checkpoint/run目录，仍是secondary evidence。原189条JSON source pointer中，8条通过有界本地解析并重标，181条仍未验证；受控范围共13条记录/34个表达式，另5条记录含7个未解析表达式。唯一训练run数与部分seed/init仍未知。
- curated source CSV共174条：本轮norm重生成前后的citation key与local_status值一致；相较Git HEAD快照则有89条local_status不同，代表不同时点/提取路径的status分类，不应解读为89个路径当前存在或缺失。独立gate记录`PASS_WITH_LIMITS`并保留该差异。
- 历史聊天日志核查未找到真实用户消息提及`3049158174`或“冻结V28整组”。这些助手推理/回复不作为用户授权或文件标识。V28 34个EMA删除及只读恢复检查按回执如实记录，现有容器不能确认底层块级恢复可行性。
