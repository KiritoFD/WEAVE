# WEAVE 4090 清理、研究总账与交付进展

更新时间：2026-12-09（北京时间）。本报告汇总本轮已取得的远端磁盘数据、旧实验清理、总账与文档状态。本轮后续清理已按要求停止；R5/P2A、ShanShui 与其它运行目录均不再操作。

## 结论先览

- 4090 Workspace NVMe 总量约 **3.779 TB**，盘点时已用约 **3.264 TB**、剩 **323.0 GB（约301 GiB，91%）**。根 overlay 是另一块挂载，另剩约 **64.3 GB（约59.9 GiB，97%）**；清理 Workspace 的 runs 不会直接释放根 overlay。
- canonical `WEAVE/runs` 初始清理前逻辑体积约 **355.61 GB**。R5/R4 第一轮清理后为 **325.58 GB**；再按回执扣除10个R5终态resume与31个R6.1重复smoke初始化文件后，当前总账为 **60,906条文件、313.19 GB**。这是基于后续回执增量更新的总账，**不是最后一次完整远端重扫**。
- 从实验意义上定义“旧实验”（排除 `v35_final`、`r4_recipe_tuning`、`r5_scratch_search`），清理后还约 **115.46 GB**。其中 **29.28 GB** 被库存分类为 checkpoint 候选；这不是可删除量，包含正式权重、resume、数据 `.pt` 和待复测资产。
- 本轮总计删除75个已完成训练的resume或哈希完全重复的smoke初始化文件，文件逻辑大小共 **42,416,062,058 B（约39.50 GiB）**。按最初清理前与最终增量账的逻辑大小相减，runs 树净少 **42,416,061,638 B**；差异是第一轮产生的9个420 B清理标记文件。`df` 可用空间在两次采样间仅增加约3.17 GB，期间仍有运行与传输活动，因此不能把文件删除字节直接说成磁盘可用空间净增量。
- 4090 的 CSD-ViT-L 已存在，权重文件 **2,438,228,893 B**，CPU mmap核对297个权重键通过。R5-WikiArt/P2A-256训练和各自9臂Test750评分已完成；完整13,500张PNG、features和checkpoint交付包尚未全部拉回。StyleGallery/Qwen-Image baseline尚未启动。
- V35配方、资产和清理手册、实验高层总览、运行总账、新域结果和LinkedIn草稿已写入仓库并分批提交。工作站V35 payload已验证；3060副本按用户要求暂缓。

## 4090 磁盘与项目占用

### 挂载空间

| 挂载 | 总量 | 已用 | 可用 | 使用率 | 说明 |
|---|---:|---:|---:|---:|---|
| `/root/Workspace`，`/dev/nvme1n1p1` | 3,779,302,944,768 B | 3,264,286,892,032 B（初次盘点） | 322,961,481,728 B（约301 GiB） | 91% | 主要数据/实验盘 |
| `/`，overlay | 1,888,578,551,808 B | 1,728,240,951,296 B（初次盘点） | 64,327,503,872 B（约59.9 GiB） | 97% | 与Workspace NVMe分开；根盘另有缓存和环境 |

删除R5十个resume及R6.1 smoke重复后，后续 `df` 快照显示 Workspace 可用 **326,132,207,616 B（约304 GiB）**、overlay可用 **64,277,676,032 B（约59.9 GiB）**。与初次盘点相比，Workspace可用空间增加约3.17 GB；中间有传输与其他活动，不能据此反推删除的实际回收字节。

### Workspace目录分布

`/root/Workspace` 树的 `du` 约 **1,848.4 GB**，其中 canonical WEAVE约 **335.0 GB**，WEAVE之外目录合计约 **1,513.3 GB**。最大条目包括：

| 目录 | 约占用 |
|---|---:|
| `xy` | 722.7 GB |
| `WEAVE_r63_online_20261204` | 108.5 GB |
| `WEAVE_r61_b128_e96_20261202_101929` | 92.6 GB |
| `WEAVE_r61_e101_resume_20261203_0400` | 71.8 GB |
| `WEAVE_r4_day_20261130_0210` | 55.4 GB |
| `WEAVE_ABLATION_SMALL_BATCH_P_V4_20261208` | 54.2 GB |
| `WEAVE_VAE` | 51.2 GB |
| `models` / `DiT` | 49.1 / 47.6 GB |
| `BACKUP_v68_base` | 41.4 GB |
| `WEAVE_ADAPT_R5` / `WEAVE_ADAPT_P2A` | 36.8 / 14.9 GB |

这些是路径目录名及体积，不代表已核实的项目归属或可清理状态。NVMe已用量与Workspace目录树之间还有约 **1.416 TB** 落在 `/root/Workspace` 之外；本轮没有做全文件系统归属扫描，无法可靠分摊到项目。

### WEAVE/runs清理前后

| 范围 | 文件数 | 逻辑大小 | 分类/说明 |
|---|---:|---:|---|
| 清理前 `runs` | 60,972 | 355.61 GB | 初始inventory |
| 第一轮后 | 60,947 | 325.58 GB | R5同step重复resume与R4周期resume已清理 |
| 当前增量总账 | 60,906 | 313.19 GB | 再扣除第二批R5终态resume和R6.1重复smoke文件；不是实时全盘重扫 |
| `runs/v35_final` | 3,572 | 161.83 GB | V35主线训练结果与大型评测/raw输出保留 |
| R4 | 709 | 17.35 GB | R4.1其他checkpoint仍保留，结果有指标取舍 |
| R5（增量账） | 755条原始清理后行中扣除10个resume后约745条 | 8.94 GB | 用户要求冻结，不继续清理；该数字是增量账推算，不是完整重扫 |
| 更老实验（排除上面三项） | 约55,867 | 115.46 GB | 数据/缓存约65.41 GB；checkpoint候选约29.28 GB；其他约19.54 GB；实验记录约1.23 GB |

老实验最大的目录族包括 `v28_unified` 13.33 GB、`sparse16_cleave_16h` 10.01 GB、`v24` 9.06 GB、`v20` 7.96 GB、ShanShui几个训练目录约6.36–6.86 GB、`v27_mainline` 5.63 GB、`v34_frontier` 5.33 GB、`v25` 5.21 GB。目录体积是保留数据、权重、日志和生成输出的总和，不等于回收潜力。

## 已执行的远端清理

| 批次 | 位置/类别 | 操作 | 删除文件大小 | 证据与保留边界 |
|---|---|---:|---:|---|
| R5第一批 | R5 seed42 all-SWD-off | 删除14个普通 `resume.pt`，保留同step final resume | 13,986,596,508 B | 仅比较P `model/ema` 与E `model/disc`；没有比较optimizer/RNG及E `ema_shadows`。所以只删除普通副本，不删各臂final resume |
| R4 | R4.1十个已结束P臂 | 删除step200/400周期resume | 16,039,159,280 B | 同臂step500/600完整final resume、各final/online/tail-SWA、四份750评分及JSON/日志保留。R4仍为`PARTIAL_BLOCKED` |
| R5第二批 | 已结束的P01/P05/P2500/P5000、E02/E03/E04/E06/E2000/E4000 | 删除10个完整终态resume；保留P00/P04/E00/E01完整恢复点 | 9,599,044,646 B | 四个保留resume已从4090拉回本机且SHA一致；所有被删臂独立EMA/online模型、配置、状态、日志、评分和图片仍在4090。未来要续训被删的臂须从头训练 |
| 更老R6.1 | 已结束smoke目录 | 删除31个重复的`*_step0.pt`，每个SHA组保留一份 | 2,791,261,624 B | 四个组：一个P111初始化组、两个E111初始化组、一个E000初始化组。状态均为`SMOKE/FAILED`，没有活动文件句柄。正式P111 step0及resume、smoke输出、日志/status保留 |

发现但未清理：R6.1正式 `P111/init/P_step0.pt` 与一个smoke初始化副本字节完全相同，但正式P111的`status.json`仍标`RUNNING`；另一份副本未动。ShanShui两个`substyles_cache.pt`哈希相同、合计约4.35 GB，但尚未查明消费者/运行归属，未删除。相同的多个5.06 MB `features.pt`属于评测复用特征，不作为重复垃圾清理。

## R5/P2A状态与边界

- 训练链已完成：两数据集各自P-Core 3500步、self-distillation teacher 7500 pairs、E-Core 2800步。各自9个强度臂的Test750图像生成与逐行评分已完成；指标摘要与本地JSON相符。
- R5 `P_s1.50` Cross600 CSD Top-1为69.17%，DINO-C .3933、LPIPS .6434；P2A对应为98.83%、.3472、.6420。风格判别增强伴随内容保留下降，不是全指标胜出。
- P2A原图256px，输入/评测为512px；cache为9357 train/300 holdout且类别不平衡；y16评测路径不同于正式发布的V35 evaluator，跨协议比较须单列。
- 4090上CSD-ViT-L存在，路径在`/root/Workspace/eval_cache`，文件2,438,228,893 B，297个权重键核对通过。
- 完整13,500张PNG及features/checkpoint归档仍在远端分块包；本地只有manifest/summary/指标等轻量文件，不能称作图片全量回收。StyleGallery/Qwen-Image baseline尚未具备同合同的权重与数据资产，因此未启动。
- 按最新指示冻结R5/P2A，不再清理这些目录；后续备份也暂缓。

## 文档、总账与Git进度

训练主线已按V35组织：`docs/training/`包含V35 Production配方、R5/P2A派生配方、资产下载/重建边界、清理留存表与备份计划；明确哪些资产不可由Git重建、如何获取以及当前缺口。实验总览和逐问题台账已由`docs/exp/EXPERIMENT_OVERVIEW.md`、`EXPERIMENT_LEDGER.md`串联。

本地研究总账CSV [WEAVE_RESEARCH_REGISTER_20261209.csv](WEAVE_RESEARCH_REGISTER_20261209.csv) 有 **175,106行**：60,906行清理后文件库存 + 114,200行JSON来源/pointer证据。行数不是独立实验数；JSON指标保留来源路径与pointer。逐文件盘点、R4/R5筛选、删除前SHA回执、摘要和delivery manifest均在同目录。关键清理状态和字段限制见[运行总账说明](WEAVE_RUNS_INVENTORY_20261209.md)。

相关提交：

| Commit | 内容 |
|---|---|
| `28d589bb` | 实验高层总览与4090总账初稿 |
| `7a58a132` | 清理回执、全量/指标CSV、inventory exporter、V35备份与清理文档 |
| `085456a9` | R5/P2A结果、Pareto SVG/HTML、指标边界与LinkedIn草稿 |
| `170454f5` | 第二阶段清理的增量总账与文档记录 |

Markdown链接检查`tests/test_markdown_links.py`通过。审计交付manifest内25项SHA/字节核验通过。此前清理数据的SHA账本并非所有`runs`文件的逐文件SHA；全量CSV明确记录路径、大小、mtime、inode/link、分类与建议，哈希仅在删除回执及指定交付文件中采集。

## 本地资产与未完成项

- V35训练payload在`backups/training_v35_20261209/payload`，7,113文件、5,801,832,416 B；源manifest逐文件SHA和字节复核零不匹配。它包含V35代码/配置、训练闭包与所需原图/协议资产；不含CSD裁判。
- 本机`backups/retest_r5_20261209/`暂存P00/P04/E00/E01四份完整resume、SHA manifest、远端R5清理回执和R6.1旧smoke清理回执。检查4090 Workspace时未找到被删10份resume的其它同名副本；这些臂的EMA/online模型和证据仍保留，但完整optimizer/RNG resume不能恢复。此目录与5.8 GB payload均是本机未跟踪备份，**没有加入Git**。
- 3060不稳定，当前没有验证过的备份副本；用户指示先不管3060，因此本轮没有复制。
- 完整新域图像/feature/checkpoint包仍待从4090回收；相关检索/交付tmux pane曾运行。之后应先查live状态，不能按旧快照假定传输完成。
- 旧实验其余checkpoint候选约29.28 GB，尚无充分证据整体可删。此次确定可释放的旧目录严格哈希重复仅2.79 GB，已清理；其余逐组核验工作暂停。
- 工作区还有未跟踪的`src/adapt/ops/collect.py`，不属于本轮提交；请在后续处理前确认其所属工作。

## 后续恢复时的顺序建议

1. 先重查4090 `df`、活动tmux、传输进程、锁和共享GPU状态，并区分Workspace NVMe与root overlay。
2. 先完成R5/P2A数据包回收与清单SHA验收；R5/P2A不再继续清理。
3. 只对更老实验逐组检查status、消费者、来源/替代关系、硬链接与SHA；不要按`.pt`扩展名或目录体积批删。未核清的ShanShui缓存和P111正式初始化副本保持原样。
4. 若需要更新最终占用值，对`/root/Workspace/WEAVE/runs`做一次完整远端重扫，再与增量账核对；不要将本报告中的增量ledger冒充最终live census。
5. 备份放在最后：先确认清理后的留存选择与目的盘余量，再决定是否向3060复制；3060目标为`I:\Latent_Style\WEAVE`系统上的单独I盘，不是4090目录或本机G盘。
