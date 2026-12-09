# 2026-11-30 资产清理考古

> 归档说明（2026-12-01）：本次只归档已有报告与2026-11-30审计记录，没有对4090执行扫描或改动文件。2026-11-30后段的作用域清理释放根盘与指定PNG副本空间约82GiB；之前Sparse16为独立计划清理103.07GiB，后续raw误删又损失55.42GiB。三者分事件核算，事故不计入安全回收量。高影响`execute_raw_cleanup.py`、`preview_cache_cleanup.py`、`preview_cleanup.py`以及数据转换`pack_raw_rgb.py`不作为本次普通文档归档提交内容；它们的本地脚本执行SHA见[审计文件记录](data/script_provenance_20261201.json)。旧manifest不是当前清理授权。机器路径、占用、进程和清理结果均是正文所标时间的快照。

本目录是 WEAVE 清理考古；DiT K/S4/S5 属于独立仓库，不包含在此。4090逐文件清单与缓存分类是2026-11-30历史快照，机器路径和释放量必须按正文中的日期/事件区分。`cache_cleanup_plan.json.gz` 与 `cache_disposition.csv.gz` 是逐行原始清单的可逆压缩版，现随 Git 一并归档；`asset_consolidation_20261209.json` 记录原件与压缩件的大小及 SHA256。保留压缩清单中的全部路径和统计字段。

## 4090 清理结果（2026-11-30快照）

17:57清理前快照显示`/root/Workspace`可用453.21GiB、根overlay可用18.63GiB；18:50–19:02执行作用域清理后，根overlay约40.64GiB、Workspace约512.90GiB。之后另发生旧raw误删事故，不能将两者都解释为安全回收。两个文件系统的变动分别计数。

| 文件系统 | 可回收项 | 文件分配量 | 判断 |
|---|---|---:|---|
| 根 overlay | pip 下载、旧解包、Conda 下载包 | **22.00 GiB** | 已删除下载缓存/旧解包；pip 仍可运行，Conda 仍为 22.11.1。 |
| 根 overlay | 两处 Inductor 编译缓存 | **5.74 GiB** | 当时保留；下次首次运行仍需编译，未计入实际释放。 |
| 根 overlay | `train256_full.tar`、`font_slots.tgz` | **6.40 GiB** | 当时仅逐路径/大小匹配，未计入已删除或已释放空间。 |
| 项目盘 | V25 reference 特征、V28 已聚合分片、V33 消融特征 | **6.16 GiB** | 1,853个候选当时stat核验无变化、无open FD；未删除。 |
| 项目盘 | V22/V23/V25 远端评测图库 | **60.04 GiB** | Z 盘 154,500 张备份逐张解码验证后，已移除 4090 副本。 |
| 项目盘 | 历史同轨迹中间 checkpoint | **3.59 GiB** | 旧提案 92 个；清理前需重新核对文件与保留点，未计入缓存。 |

作用域清理记录：根盘 `df` 可用空间增加 **22.00 GiB**（pip/Conda旧包及解包）；项目盘PNG图库`df`增加 **60.06 GiB**。两种文件系统分别测量，合计观测增量约82.06GiB。临时tar约6.40GiB、Workspace cache约6.16GiB与Inductor cache约5.74GiB属于当时提议/盘点，没有删除。该记录不表示当前磁盘容量。

清理前`runs/` **540.99 GiB**；盘前raw约**370.70GiB**。之后有3,322个已评分raw batch事故性缺失，详情见old_raw事故清单；旧raw/cache候选池已做stat复核但未删除。分区候选大小有嵌套与重复，不能相加当可回收空间。

研究主线是 **早期 Haar/ODE 与伪 GT → V5–V14 编辑/表征基线 → V15–V18 Flow Matching 与去风格诊断 → V19–V26 PRISM、Q32 与参考/教师路线 → V27–V33 rollout、蒸馏池、E/P 分工 → V34–V35 CLEAVE 双核定型**。V36–V37 单参考开放域独立研发。V27 真实终点小试总体 Top-1 提升但困难画派下降；全局 rollout 已评到 1,500 步，部件臂日志止于 400/1,500。R4.1 已落报告，状态 `COMPLETE_WITH_GAPS`，工作副本保留。

其他大户的清理前统计：项目盘 DiT **475.44 GiB**、共享 WikiArt **122.77 GiB**、R4 当天独立副本 **51.21 GiB**、WEAVE_VAE **47.66 GiB**、模型目录 **45.74 GiB**；根盘 `/workspace/xy/data` **149.64 GiB**、`/opt/conda` **84.33 GiB**、`/tmp` **48.59 GiB**、`/root/WEAVE_v36` **26.81 GiB**。`/tmp/style_matrix_inputs_20261026.tar` 里仍有一份在 DiT 正式树未匹配的 checkpoint，**5.66 GiB 的整包暂留**。容器可见的 Workspace 与设备已用空间差约 1.25 TiB，不能给差额按项目分账。4090 的 WEAVE 工作树无 `.git`，Git 瘦身不会腾出这块项目盘空间。

Sparse16计划清理释放103.07GiB，并保留完整750任务评分。不同时间另发生误删132个评测臂的3,322个raw batch，事故记录55.42GiB Workspace增长；99,000条逐任务分数仍在，但被删RGB/latent未找到备份。这是损失，不是可计入收益的清理。旧清单仅作事故记录，本次Git归档没有再清理远端或本地资产。

## 阅读顺序

1. [WEAVE 实验考古](01_WEAVE_experiment_archaeology.md)：从早期 Haar/ODE 到 V37 的实验结论、留下的模型/数据证据与 checkpoint 去留原则。
2. [WEAVE 缓存来源与依赖](02_WEAVE_cache_provenance.md)：主线缓存、历史 teacher/pool、可重建 cache、raw/measured/holdout/calb。
3. [4090 磁盘、Git 与事故记录](03_disk_git_cleanup.md)：两种文件系统、各仓库/临时目录/系统缓存、Git 体积和误删实录。
4. [清理摘要](data/summary.json)：安全清理量、候选未删除量与事故损失分项计数。
5. [Z 盘 PNG 备份复核](data/png_z_recheck_20261130.json)：V22/V23/V25 的 154,500 张评测输出按路径和字节数核验。
6. [事故执行记录](data/old_raw_cleanup_execution_20261130.json)和[逐项事故复核](data/post_delete_audit_20261130.json)：132臂已评分raw batch事故与逐臂残存样本核对；被删RGB/latent不可恢复。
7. [精选盘前盘后与cache审计](data/live_disk_20261130.json)、[指定清理执行记录](data/cleanup_execution_20261130.json)、[live cache核查](data/live_cache_candidate_audit_20261130.json)、[V28 shards核验](data/v28_pool_shard_audit_20261130.json)。
8. [临时归档与旧训练目录复核](data/tmp_asset_archive_audit_20261130.json)。
9. 历史原始逐路径计划/CSV经gzip无损归档：[cache_cleanup_plan.json.gz](data/cache_cleanup_plan.json.gz)、[cache_disposition.csv.gz](data/cache_disposition.csv.gz)。`preview_cache_cleanup.py` 默认读取压缩 JSON 且执行清理始终被禁用；只读 stat 检查用 `audit_live_cache_candidates.py` 并默认读取压缩 CSV。两个工具仍保留专用参数覆盖输入文件路径。

本报告作为 11 月 30 日资产考古快照保存在此归档目录；不并入当前组件文档首页的活动导航，也不覆盖之后更新的磁盘状态。

## 分类口径

| 分类 | 含义 |
|---|---|
| 需要留存 | 当前 R4 训练/评测依赖、模型依赖、结果与独立泛化/校准证据，或无法由最终聚合池还原的筛选候选。 |
| 需要冷备 | teacher targets、不可替代的逐任务结果、独立监督关系；先验证归档可用、能关联 run 和 manifest，再评估远端副本。已核对的 PNG 冷备继续留在 Z 盘。 |
| 可评估回收 | 来源明确、能由保留原图/encoder/代码或已校验聚合池重建，且不属于活动 R4 路径；关闭原路线并接受重建成本后再列删除项。 |
| 暂缓 | 活跃进程、评分缺失、来源/下游用途未证实的模型、raw、tar 包或共享数据。 |

## 只读复核命令

在 4090 WEAVE 根目录使用 cu121 Python 3.11，检查已登记候选文件 stat 与打开的 FD。输出显式说明不做 hash、不删除：

```bash
/opt/conda/envs/cu121/bin/python docs/1130clean/scripts/audit_live_cache_candidates.py
```

缓存候选stat审计记录在[live_cache_candidate_audit_20261130.json](data/live_cache_candidate_audit_20261130.json)：1,853项当时匹配inventory、0个打开FD；候选未删除。V28 tensor复核见[v28_pool_shard_audit_20261130.json](data/v28_pool_shard_audit_20261130.json)，PNG冷备见[png_z_recheck_20261130.json](data/png_z_recheck_20261130.json)。之后已知有raw事故，不能沿用早期“未触碰raw”摘要；完整事件见README中链接的执行记录。

`data/cache_cleanup_plan.json.gz` 是历史盘点，不是删除脚本的输入执行授权；其中包含大量逐文件路径/stat 行。`data/cache_disposition.csv.gz` 是更易筛选的逐项分类表。二者解压后须与 `asset_consolidation_20261209.json` 所列原件字节级一致。旧 raw 执行记录记录事故造成3,322个raw批次缺失；不得重放该清单或将当时留下的代表批次当作完整输出。
