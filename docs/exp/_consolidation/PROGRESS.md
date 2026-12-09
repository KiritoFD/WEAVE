# WEAVE研究收尾进度

更新：2026-12-10。目标范围内可执行收尾工作：DONE；研究原始证据缺口与共享Git提交边界见末尾。4090最后服务/空间复核于05:43 +08；3060备份于05:22 +08完成HDD内容验收、junction回读；工作区本地census基准为HEAD `a4baa0b9ce0c923c80d1a8d4ec8ffdf04cb2306f`。本页为唯一任务台账。HEAD-相对任务差异清单见`.work/weave_consolidation/git_scope_audit.json`；共享代码/并行文件不纳入本任务提交。

| 工作项 | 状态 | Owner | 独占写入范围 | 验收/下一步 |
|---|---|---|---|---|
| P0来源/文档census | DONE | source_inventory/root | `.work/weave_consolidation/`及`docs/exp/data/source_inventory.csv` | 48,179源文件metadata；复用175,106行总账，source/pointer键无重复；未重新全扫4090冻结树 |
| 4090服务/空间保护 | DONE | remote_guard/root | `.work/weave_consolidation/remote_guard.json` | 最后05:43快照：Workspace剩567,620,722,688 B，overlay剩58,486,976,512 B；DiT `/config`仍HTTP 200；tmux DiT/隧道/adapt检索与delivery session保留；GPU0约2.6GiB/24GiB、0%。另有其他线程`WEAVE_24H` validate-only GPU进程未碰 |
| 研究证据分片 | DONE_FOR_REVIEW | 11专题owner/root | `shards/*.json` | 70个curated family；失败、计划、负结果、协议差异及原始来源缺口分层标注。索引并不证明unique训练run总量 |
| 规范化实验/身份索引 | PASS_WITH_LIMITS | root/local_auditor | `src/research_assets/ledger/normalize.py`与`docs/exp/data/research_*` | 本地审计13项PASS_WITH_LIMITS：70 families、196 run refs、69 checkpoint refs、366 eval workpoints、424 evidence refs、174 curated source refs；153非推理且非failed/planned refs缺seed/init；unique training runs未知；189 source JSON pointers保持未验证 |
| 架构/模型文档 | DONE | docs_arch_merge | `docs/architecture/README.md`、`docs/model/README.md` | 合并7份冗余页面，源文本净减6,294 B |
| 方法/理论文档 | DONE | docs_method_merge | `docs/method/`、`docs/theory/` | 合并4份冗余正文，净减7,144 B |
| 训练/工程文档 | DONE | docs_training_merge/root | `docs/training/`与交叉索引 | 唯一V35 Production recipe；Production、metric-specific Best observed、Recommended next分开 |
| README/实验总览/台账 | DONE | root | README与`docs/exp/`权威报告 | README 77行、6项科学发现；Production/Best observed/Recommended next与Test750/seed/指标边界明确 |
| 历史文档/CSV收束 | DONE_WITH_RECEIPTS | root/docs owners | `docmap_archive.json`、`docmap_method.json`及交付manifest | 旧archive同SHA副本2份/5,442 B，重复source CSV 24,845,742 B，AUDIT_REPORT 13,660 B、storage status report 38,111 B、CLEAVE audit-plan 18,399 B删除前已迁移独有事实；来源CSV、逐臂指标和协议限制均保留。CLEAVE原文SHA副本留隔离review workspace |
| 4090旧资产审计 | DONE_WITHIN_EVIDENCE_BOUNDARIES | root | 非冻结旧WEAVE runs | V20/V24/V25/V26/V27/V28/V34/Sparse16专项均0 B有证据可删；29.28 GB checkpoint分类不是释放量；R5/P2A、ShanShui、生产、共享依赖均保护 |
| 3060 WEAVE清理 | DONE_NARROW_SCOPE | root | 仅`I:\Latent_Style\WEAVE` | 删除有源码配对的37个根`__pycache__/*.pyc`，849,592 B；2个无源码pyc及所有数据、权重、结果、`_tmp` tensor、junction目标保留 |
| 3060 HDD与I盘备份 | DONE_VERIFIED_ON_HDD_AND_I_LINK | root | F盘HDD实体归档与I盘junction | 7,113 payload文件+6 resume/manifest/receipt项，7,119项/10,189,586,679 B逐项路径、大小、SHA全通过；F盘ZIP传输临时件随后删除并回收10,194,230,109 B；I盘junction回读指向F盘实体 |
| 独立验收 | PASS_WITH_DISCLOSED_SCOPE_INCIDENT | root/local_auditor | 本机index/schema/links/Git与服务快照 | index PASS_WITH_LIMITS；links、py_compile、JSON/CSV parse、git diff check通过；P1/P7、S10 alias、checkpoint分类通过。记录一次中止的source-path scope incident；其direct-resolve计数作废 |

## 已确认事实与缺口

**子代理审计范围事件（已停止）**：一名独立ledger agent曾将189条JSON来源pointer尝试直接解析到来源路径，可能包含4090远端或冻结runs；只读路径访问，未写、未哈希、未修改资产。Root收到报告后立即中断/禁止进一步source-path访问，相关direct-resolution计数完全作废。之后的最终索引复核严格仅读本地已生成的规范化JSON/CSV（`.work/weave_consolidation/final_audit_local_only.json`），189条均标记未验证pointer。

- 根目录`TASK.md`不存在；只把DiT项目TASK作为调度方法参考，不借用其授权、机器边界或数据内容。
- 研究source register保持175,106行不变：60,906文件库存+114,200 JSON source/pointer记录；6541 JSON源、5420有selected extraction fields、1121无抽取字段；source+pointer无重复。行数与JSON pointers均不是实验数。
- run references按活动标签分为78 unknown、76 reported training attributes、27 unverified training prose、10 inference/measurement、5 failed/planned。153条非推理且非failed/planned refs缺seed/init；unique训练run总数未知。
- checkpoint refs按checkpoint自身路径与原4090 inventory分类：47无路径，15仅该inventory可见（非当前远端证明），3未出现在4090 inventory，2本机真实checkpoint文件，1外部/冻结，1为manifest非权重文件。S10 aliases按同包SHA归并。
- 4090当前NVMe空间与12/09目录大类清单不在同一盘点时刻；不能用差额推算“其他项目”占用。实时runs树一次目录测量316,629,807,104 B，与旧60,906行/313.19 GB增量账口径不同，未伪称已重建完整库存。
- 3060 I盘剩25,466,814,464 B；WEAVE原占用约181,061,889,939 B。旧`WEAVE_TRAINING_BACKUP_20261209`约15.24 GB且与本机manifest不符；未删除、未计入有效备份。新已验闭包放在I盘WEAVE路径的junction，实体位于F盘同一2TB HDD内的独立WEAVE clone备份目录。原旧目录继续保留。
- F盘transit ZIP用于传输，已确认远端SHA与本机相同；远端解包工具失败后改用Python标准ZIP提取，CRC及已有每文件manifest验证7,119项通过。transit ZIP随后删除，保留的是解包实体归档和I盘junction。没有新增模型/权重SHA计算，只复用已验manifest，并依据manifest校验传输后目标内容。
- **审计边界事件**：一名独立台账子代理在JSON pointer审计时曾误把索引引用路径直接用于路径解析，可能包括冻结/远端runs；只读尝试，未写入、哈希或修改。已立即中断且停止后续路径读取；其直接解析计数作废、不进入结论。索引将189个JSON来源标为“引用存在但pointer未验证”，没有宣称其可解析。
- 文档净量：HEAD tracked docs为837/511,354,987 B、Markdown158/1,708,897 B。当前共享tree一次快照为832/490,697,864 B；包括baseline-comparison并行新增12项/2,721,515 B（其中1项Markdown 8,007 B）。为审查本任务路径，排除该并行集合后为820 docs/487,976,349 B、Markdown142/1,664,190 B。该scope snapshot相对HEAD减少17 docs路径/23,378,638 B及16 MD/44,707 B；精确内容由迁移表、CSV回执和本地恢复副本复核。未计入并行新增及其他非本任务文件。ignored archive另记1119/8,117,684→1117/8,112,242 B，未搬树。
- 科研一手证据缺口（如早期V4–V11原始run）和189个source JSON pointer仍未验证；任一未来检查需对明确本地subset限定，禁止直接遍历索引任意path。共享工作树未stage/commit/push。共有12项baseline-comparison并行新增及其他线程源码差异；本任务的候选提交范围仅限此progress中有path ownership的docs/exp、docs/ablation/conclusions.md、docs/exp/EXPERIMENT_LEDGER.md、README/docs nav、`src/research_assets/ledger/normalize.py`和其research index输出。不要提交src/eval、src/train其他既有共享差异、backups、`.work`、合同文件或并行baseline比较。
