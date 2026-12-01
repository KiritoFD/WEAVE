# WEAVE 缓存用途与清理判断

> 历史快照：原始文件清单为2026-11-30 04:07 CST；4090 cache/进程检查16:48 CST；V28张量检查15:45 CST。后续另发生清理和raw删除事故，详见[磁盘报告](03_disk_git_cleanup.md)。本次只整理文档，不表示当前磁盘状态。

本页区分缓存对当前 R4 的作用和历史复现实验价值。旧版本目录仍可能是现役训练输入；raw 结果则可能没有运行时依赖，但仍有已测指标或论文证据价值。Sparse16 的 103.07 GiB raw 已删除；132 个旧 raw 臂的意外删批次事件在磁盘报告记录。除此之外，本轮只清理根盘下载缓存和指定 PNG 图库，未清其他 Workspace cache、raw 或模型。

逐文件用途、主线读取、measured 结果和建议处置见 [cache_disposition.csv.gz](data/cache_disposition.csv.gz)；机读历史审计见 [cache_cleanup_plan.json.gz](data/cache_cleanup_plan.json.gz)，是历史路径清单，不是当前删除清单。原始inventory记录39,266行，后续审计版本的行数和stat字段略有调整；各计数以对应归档JSON/CSV中的具体版本为准，不能视为当前磁盘计数。

## 决策口径

| 分类 | 适用情况 | 处理 |
|---|---|---|
| 核心保留 | 当前 R4 train/eval/inference 显式读取，或支撑最终 P/E 权重条件 | 保留 |
| 历史实验/训练复现 | 旧臂的 teacher endpoint、真实/乱配 pairs、模型特征或 checkpoint 输入 | 不因版本旧而删除；先留训练复现资产 |
| 可重建候选 | 可由保留原图、任务表、权重和代码重算，且没有活动主线读取 | 只记录候选；关闭复现路线后再做删除决定 |
| 评分完整的 raw | `batch_*.pt` 含 RGB+latent，配套有 750 任务 measured | measured 不能替代生成图；逐臂审阅结论和样图后再决定，禁止按 sweep 标签整体清理 |
| holdout/calib | 独立泛化评估或参数选择数据 | 保留，不与 ordinary test raw 混算 |
| 预训练权重 | Transformers/VAE backbone 下载资产 | 本地或离线备份真实可加载之前，不删除 |

## 原审计快照中的 R4 缓存依赖

这些文件或目录在2026-11-30审计时被配置/代码直接引用，不能因名字叫cache就清。引用在 `exp/r4_recipe_tuning/config.py`、`configs/training/*_r4_template.json` 和 `docs/system/optimization/training/r4_config.json` 中可见。下表标注的是该时点依赖；此后配置/队列有变化，当前用途仍须以新的manifest/代码检查，不能按表直接删：

| 4090 路径 | 大小 | 内容与生成方式 | R4/主线读取证据 | 决定 |
|---|---:|---|---|---|
| `runs/v18/cache/ccf_pool_cache.pt` | 1.329 GiB | 4400 train 和 300 holdout 的 z、sid/ID、C64/Y64、DINO16、style bank。V18 用冻结 VAE/features 和数据 manifest 构建。 | R4 E/P、holdout evaluator、V32/V34/V35 builder 读取。 | **核心保留**；身份/顺序锚点 |
| `runs/v18/cache/test750_struct_cache.pt` | 0.160 GiB | 固定 task750 source 的 C64/DINO16。 | R4 config、E/P 训练验证和 test750 evaluator 读取。 | **核心保留** |
| `runs/v19/cache/v19_foundation.pt` | 0.022 GiB | train-only 正交纤维、画派先验和 train features。 | R4 config 及 E-Core/duel 训练路径读取。 | **核心保留** |
| `runs/v21/cache/v21_stiefel_ref_cache.pt` | 0.528 GiB | train/holdout/test750 的 Q32、Y16/Y32、basis、reference features/core neighbors。 | R4 duel、V23–V34 多个 builder/evaluator 读取。 | **核心保留** |
| `runs/v28_unified/pools/pool_C.pt` | 0.928 GiB | 1200 ER/Uki 监督行，含真实终点、forward teacher、shuffled control、Q32/CNX/Y 条件。 | R4 P-Core 配置当前训练输入。 | **核心保留** |
| `runs/v28_unified/pools/pool_V22_clean.pt` | 0.984 GiB | 7500 条 V22_clean hiC/hiS endpoint pairs。 | R4 E-Core 配置当前训练输入。 | **核心保留** |
| `runs/v32_nodino/cache/cnx_stiefel_cache.pt` | 0.528 GiB | CNX 384→32 Stiefel basis 与 train/holdout/test750 Q32。 | R4 teacher/readiness、holdout、deploy bundle 使用。 | **核心保留** |
| `runs/v32_nodino/cache/k8_cnx417_bank.pt` | 0.488 GiB | CNX RGB mean 384 + Oklab 27 + Haar 6 的 K8 bank 和成员索引。 | R4 assets/eval/calibration/analytic support 使用。 | **核心保留**；V20/V29 bank 不能替代 |
| `runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt` | 0.016 GiB | E-Core 的 raw feature conditioning statistics。 | E-Core R4 warm start 和条件构造读取。 | **核心保留** |
| `runs/v34_frontier/cache/v34_analytic_priors.pt` | 0.002 GiB | 五画派 analytic priors。 | R4 conditioning 与 P evaluation 显式读取。 | **核心保留** |
| `runs/v34_frontier/cache/v34_style_instances.pt` | 0.067 GiB | 4400 train 的 CNX417/texture684/knn8/style representatives。 | R4 asset audit、V34 P-Core builder 与 K8 身份检查关联。 | 先保留；R4 结束后检查 checkpoint/bundle 是否已自包含，再定是否删除重建件 |

R4训练目录`runs/r4_recipe_tuning/**`、条件缓存、校准与评价输出在历史检查时全部保留。其后R4.1 continuation于2026-11-30归档为`COMPLETE_WITH_GAPS`，状态与未实现项详见[完整结果报告](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)。旧PID与工作目录均为历史记录，不能用于判断当前是否在跑或当前cache消费者。

## 旧训练缓存和 pool

| 路径 | 大小 | 文件内容 | 主线/未来用途 | 判断 |
|---|---:|---|---|---|
| `runs/v18/cache/b4_ld4plus_pairs_5k.pt` | 约 0.56 GiB | 5000 条 V18 B4/LD4+ source-target teacher endpoints。 | R4 当前用 Pool C/V22_clean；V18 B4 复现实验会用。 | 留历史 teacher 监督。若彻底关闭 B4 复现，再考虑冷备后删除。 |
| `runs/v18/cache/pool_manifest.json` | 极小 | V18 pool 的 split、源 ID、配方记录。 | provenance 和 pool 重建。 | 保留。 |
| `runs/v19/cache/v19_sweet_pairs_hybrid_500.pt` | 极小 | V19 hybrid 500 pairs 与 endpoint。 | R4 不读；V19 训练复现。 | 保留历史监督对。 |
| `runs/v20/cache/core_knn_bank.pt` | 0.034 GiB | K8 core indices/submode/exemplar feature bank。 | V32 builder、V29 audit、R4 K8 identity audit 仍会检查。 | 保留。 |
| `runs/v20/cache/vivid_submode_bank.pt` | 0.034 GiB | vivid submode prototypes 与 exemplar tokens。 | 当前 R4 不读；旧 V20 solver。 | 可重建但仅约35 MiB，暂留。 |
| `runs/v20/cache/flash_distill_pairs_core.pt` | 0.076 GiB | 2500 条 Flash student teacher pairs。 | 当前 R4 不读；V20 Flash 重训输入。 | 留训练复现；它是监督目标，不是普通特征 cache。 |
| `runs/v20/cache/t4_latents_750.pt` | 0.023 GiB | 固定 T4 的 750 endpoint latents。 | V26/V22 decoder 对照有复用价值。 | 留论文输入。 |
| `runs/v22/cache/t4_latents_750.pt` | 0.023 GiB | V22 目录下 T4 750 latent 副本。 | 当前无直接主线读取。 | 来源/逐项同一性未核实，暂留。 |
| `runs/v24/cache` | 0.675 GiB | V24 p0 latents、CNX features、M5 bridge pairs、reference teacher pairs。 | R4 不读；V24 One-shot/reference teacher 复现。 | teacher pairs 留历史；普通 features/latent 可在关闭 V24 重跑后删。 |
| `runs/v25/cache/train_latents_4400.pt` | 0.537 GiB | 包含 `z_p1_tr/z_d6_tr` teacher endpoints、anchor latent 与 `teacher_spec`。 | V25 Mechanism A/B 读取；V26 GPU causal audit 也直接载入；不是 V18 z 的普通重复副本。 | **历史监督资产，保留或先备份**；重算要重新跑 endpoint teachers。 |
| `runs/v25/cache/ref_feats/` | 2.794 GiB | 1778 个 ref-keyed reference encoder 特征文件。 | V25 reference inference 用，R4 不读。 | **可重建可删**：固定 reference 图片和 encoder 可重算；关闭 V25 inference 后释放。 |
| `runs/v25/cache/*teacher*` | 余量 | 多版本 reference teacher pair/endpoints。 | R4 不读；V25 方法复现。 | 留监督数据；确认路线冻结后转冷备。 |
| `runs/v26/cache/l1_teacher_v22dual_crossstyle.pt` | 0.983 GiB | V22Dual cross-style teacher 输出 latent。 | R4 不读；V26 L1/因果审计。 | 留历史 teacher endpoint。 |
| `runs/v26/cache/sd0_vae_full/` | 0.312 GiB | SD0 VAE safetensors 和配置。 | R4 用 S10/现役 backbone，不读取；V26 解码器对照需要。 | 先验证本地或离线备份可真实加载；之后可只删除远端副本。 |
| `runs/v27_mainline/cache` | 1.882 GiB | cheap anchors、dir1 teacher endpoint 和 Part Bank。 | R4 不读；V27 stage2 蒸馏重训。 | teacher input 留历史复现。 |
| `runs/v27_mainline/prism1_unified/cache` | 0.536 GiB | 23 个统一学生 teacher-condition 输出切片。 | R4 不读；V27 student 重训。 | teacher targets 计算成本高，留历史复现。 |
| `runs/v28_unified/cache/pure_train_subschool_bank_k12.pt` | 0.091 GiB | K12 train-only exemplar 的 VGG/CNX/Q32/Oklab/Haar features。 | 只给 TTO ablation 使用，R4 默认不用。 | 可重建；低优先级暂留。 |
| `runs/v29_biglittle/cache` | 0.028 GiB | E latent 与 4400×417 RGB-DINO K8 bank。 | R4 使用 CNX417 而不是这个 RGB-DINO bank；V29 复现读取。 | 留旧实验，明确与 V32 bank 不同。 |
| `runs/v30_decoupled/cache/v30_edge_interior_cache.pt` | 0.003 GiB | 4400 条 edge/inside energy 与路由。 | R4 不读；V30 p12 builder。 | 仅3 MiB，可重建；不列清理优先级。 |
| `runs/v31_editflow/cache` | 1.757 GiB | 五画派 Pool C 和 RCSM region bank。 | R4 不读；V31 EditFlow/NeutralBridge 训练。 | 留历史监督复现。 |
| `runs/v33_semantic_control/cache` | 1.346 GiB | Q64/hi32、routing/energy、perturbation features。 | `p_core.py` 的 adapter ablation 路径读取；当前 R4 runner 设 `use_adapter=False`，默认续跑不读。 | V33 新消融可重建，但三项仅累计约 1.35 GiB；留着对继续复现有用，低优先级再议。 |
| `runs/v35_final/cache/content_ablation_reps.pt` | 0.249 GiB | train-only content ablation representatives。 | R4 不读；V35 ablation。 | 可重建；暂留，报告和生成代码保留。 |

## V28 pool 分片

分片不都是主训练数据。R4 读聚合的 `pool_C.pt` 和 `pool_V22_clean.pt`，V28 构建脚本用 shard 断点续跑。四组分片合计约 2.07 GiB，聚合池另计：

| 路径 | 大小 | 内容 | 验收状态 | 建议处置 |
|---|---:|---|---|
| `runs/v28_unified/pools/shards_pool_A/` | 1.100 GiB | 24 个 T1/T4 Pool A teacher shards。 | 4090 CPU mmap 实测：7500行 aggregate、24 shards、6000有序 cross-ID、recipe ID、逐行监督张量均一致。 | 与完整 `pool_A.pt` 重复；池本体保留。shards 可在确认不再需要 build resume 后评估释放。 |
| `runs/v28_unified/pools/shards_pool_B/` | 0.551 GiB | 24 个 T2 Pool B teacher shards。 | 4090 CPU mmap 实测：7500行 aggregate、24 shards、6000有序 cross-ID、recipe ID、逐行监督张量均一致。 | 与完整 `pool_B.pt` 重复；聚合池保留。 |
| `runs/v28_unified/pools/shards_pool_C/` | 0.054 GiB | 7 个 Pool C real-to-synthetic candidate shards。 | 4090 CPU mmap 核对1760 candidate IDs、1200 selected IDs和recipe ID；选中集是严格子集。 | **保留**；560个筛掉来源不能由聚合池恢复。 |
| `runs/v28_unified/pools/shards_pool_V22_clean/` | 0.367 GiB | 24 个 V22_clean endpoint shards。 | 4090 CPU mmap：7500 行 aggregate、24 shards、6000 有序 cross-ID、recipe ID、逐行监督张量均一致。 | 0.367 GiB 可回收候选，保留聚合池。 |

## 已评分 raw 输出

raw batch文件结构通常是 `ids`、`rgb_u8 [N,3,512,512]`、`z_final [N,4,64,64]`。2026-11-30事故前统计`runs/**/raw`约370.70GiB，含核心模型输出、holdout、校准和历史sweep。Sparse16的103.07GiB是早前计划清理，并保留完整750任务评分；之后另有132个已评分普通臂的3,322个batch意外丢失，约55.42GiB。原始RGB/latent未找到备份；measured/meta和少量代表batch仍留。任何旧清单不可重入。原图和checkpoint理论上能重新生成新样例，但不能恢复原始像素/latent/随机realization。**逐任务分数、meta、task manifest、teacher/真实配对关系和代表图不能由measured替代**。

评分检查匹配了 1,030 个 raw 目录。历史臂通常配 test750 Cross600+Same150；V35 `calib/raw` 中 40 个臂属于 300-task 参数校准，不是正式 test750。暂缓两个已确认的未匹配 raw：`runs/v27_mainline/raw/D1_2_g10_rk2_4`、`runs/v31_editflow/raw/A3_PStar_RegionalCorr_a50_s075`。其余 33 个未匹配项属于 cache/pools/其他结构目录，已记录用途，不按 missing score 判断。

| 路径 | raw 大小 | 已测目录 | 初步决定 |
|---|---:|---:|---|
| `runs/sparse16_cleave_16h/raw` | ~~103.07 GiB~~ 已释放 | 180/180 有 750 任务分数 | 2026-11-30 已删除 17,100 个 batch/meta 文件，释放分配块 110,675,312,640 bytes；measured、latents、traces、state、REPORT、DECISIONS 和 frontier 均保留。执行记录见 [sparse16_raw_deletion.json](data/sparse16_raw_deletion.json)。 |
| `runs/v35_final/raw` | 135.35 GiB | 主raw + 独立 calib/holdout | 36 臂共丢失 414 批；全量 measured/meta 和代表 batch 仍在。 |
| `runs/v34_frontier/raw` | 30.82 GiB | 74/74 有测量 | 18 臂共丢失 342 批；D_merged_winner/A3/wrong-target/capacity对照未触及。 |
| `runs/v33_semantic_control/raw` | 25.42 GiB | 57/57 有测量 | 16 臂共丢失 304 批；measured/meta与代表batch仍在。 |
| `runs/v32_nodino/raw` | 18.27 GiB | 39/39 有测量 | 9 臂共丢失 171 批；E/P winner、K8/Q32及wrong-id对照未触及。 |
| `runs/v31_editflow/raw` | 16.14 GiB | 38/39 有评分 | 15 臂共丢失 285 批；唯一缺评分arm未触及、暂缓。 |
| `runs/v30_decoupled/raw` | 10.10 GiB | 20/20 有评分 | 3 臂共丢失 57 批；其它对照未触及。 |
| `runs/v27_mainline/raw` | 39.28 GiB | 81/82 有评分 | 14 臂共丢失 1,224 批；joint/structure现各留10/6批；对齐/乱配/teacher/Stage2对照未触及。 |
| `runs/v24/raw`、`runs/v26/raw` | V24 9.06 GiB；V26 17.55 GiB | V24 11 臂共 275 批；V26 10 臂共 250 批 | measured、基线与代表样例留存；受影响臂其余 raw 无法恢复。 |

Sparse16 raw 的 **103.07 GiB 已实删**。另有 V24、V26、V27 Mainline、V30–V35 的 **132 个普通旧评测臂**被误删3,322个raw batch，Workspace空闲增加55.42GiB；这属于事故损失，不能记作清理收益。每臂meta/measured仍保留task分数，但被删RGB/latent无远端备份。逐项inode/mtime/bytes、缺失和剩余batch见[事故清单](data/old_raw_cleanup_plan_20261130.json)和[执行记录](data/old_raw_cleanup_execution_20261130.json)。这些清单是审计证据，禁止重放。完整raw/measured保留规则见[清理归档说明](README.md)。

V35 的受影响 sweep arm 不含 P5/P7/P8/P9、wrong-target、tau0、最终点和 decoder/teacher 对照；V27 的 aligned/shuffled/teacher、sharp-bridge 与 Stage2 对照未触及。132臂完整逐任务评分仍在；代表样本各臂约25–50 task。其余候选 batch 无备份。

## Measured、calib 和 holdout

`measured/` 保存每个任务的裁判 features/eval/summary，记录 Top-1、内容、风格、LPIPS、Wrong Target 和 source-cluster CI。保留 measured 会保住可报告指标，但不能替代少数原图样例和 teacher pairing 证据。优先把测量结果压缩打包备份；不要把 146 个 V29 features tensor 或 V35 per-task JSON 当成可再生图片。

- `runs/v35_final/calib`：P6 train-calib 300 tasks 和校准参数证据，保留。
- `runs/v34_frontier/holdout`、`runs/v35_final/holdout`：独立作品/seed holdout task spec、RGB/latent 和 measured，保留。
- `runs/v29_biglittle/measured`、`runs/v34_frontier/measured`、`runs/v35_final/measured`：报告所用逐任务裁判结果，保留或做本地冷备份后再考虑远端移除。
- `runs/v27_mainline/raw/followup_*`：aligned/shuffled/teacher 与时钟/起点干预配对；全量 batch 未触及，继续保留。

## 完整逐文件清单

[cache_disposition.csv.gz](data/cache_disposition.csv.gz) 对 raw 文件记录目录、评分路径、measured 状态与事故备注；cache/pool 记录来源、主线读取和重建关系。目录汇总行只供统计，不能作为删除路径。当前 live stat/open-FD 复核见 [live_cache_candidate_audit_20261130.json](data/live_cache_candidate_audit_20261130.json)：1,853 个候选全部匹配原 stat，0 个打开 FD；这证明当时没有文件占用，不能替代用途与科学价值判断。完整 tensor 逐项复核见 [v28_pool_shard_audit_20261130.json](data/v28_pool_shard_audit_20261130.json)。

审计数据 `data/reclaim_audit_20261130.json` 与旧 raw 清理计划仅用于事故记录；不能重建/执行旧 raw 清理清单。事故发生后 `execute_raw_cleanup.py`、`preview_cache_cleanup.py`、`preview_cleanup.py` 均拒绝执行删除。

## 当前去向与可释放容量

| 类别 | 当前占用 | 删除后信息损失 | 建议 |
|---|---:|---|---|
| 当前 R4 cache 与聚合 pool | 已列出的 11 个显式/关联资产约 **5.05 GiB**；其余历史 teacher 另计 | 会失去当前训练、验证、条件控制或历史主线复现输入 | **留存**，不列候选 |
| V28 Pool A/B/V22_clean shards | **2.02 GiB / 72 files** | 不损失聚合张量；失去分片断点续跑能力。Pool A/B/V22 shards 与聚合池内容重复，不重新训练学生也可从聚合池恢复 | 张量与聚合池逐项完全一致；只有决定关闭 Pool rebuild 后才考虑删除。Pool C shards 另保 560 个落选候选，**留存**。 |
| V33 cache | **1.35 GiB / 3 files** | features 重建需重新跑 V33 诊断预计算；未来如果新开诊断仍可复用 | R4 当前不读、来源明确、输入组件可重建；路线关闭并保留报告后，列为可释放候选。 |
| V25 ref features | **2.79 GiB / 1,778 files** | 失去即时 V25 reference inference 命中；可从参考图+encoder 重编码，且该 V25 路径会回写相同目录 | 当前 R4 不读，4090 当前没有 WEAVE runner；若未来重新做 V25 inference，清后会付重编码成本。可释放，但应先归档 cache metadata/文件名 provenance 或重跑时重建。 |
| Conda archive 包 | 盘前 **3.14 GiB / 234 archives** | 下载包须联网重下；conda 环境和已展开包保留 | 已移除 dry-run 指定的 234 个归档；`conda --version` 正常。 |
| pip 下载缓存 + stale pip-unpack | 盘前 **18.85 GiB / 3,009 files** | 丢失 wheel/http 下载缓存；需要时可重新下载 | 已清空大部分 pip cache，并移除 238 个旧解包目录；pip CLI 正常。详细释放量见[执行记录](data/cleanup_execution_20261130.json)。 |

17:57 CST 清理前复核：V25、V28、V33 在 Workspace（当时余 453.21 GiB），pip/Conda 在根 overlay（当时余 18.63 GiB）。Workspace cache 不会缓解根盘空间。根盘另有两处 Inductor 编译缓存共 5.74 GiB，继续保留；HF、Torch hub 中的预训练权重也保留。

## 评测图库备份

远端 V22/V23/V25 图库原有 **154,500 张 / 59.74 GiB 逻辑字节 / 60.04 GiB 分配空间**，目前已移除。删除之前再次对照远端 inode、大小、mtime 与 Z 盘清单；Z 盘路径/大小全匹配，154,500 张均可解码为 512×512 PNG，并取 10 张与远端逐字节比较。Z 盘归档在 `Z:/WEAVE/archives/4090_nonrebuildable_png_backup_20261130/`，包括之前修复的截断 PNG。G 盘部分副本不作备份。详见 [执行记录](data/cleanup_execution_20261130.json) 和 [Z 盘核对记录](data/png_z_recheck_20261130.json)。

V22/V23/V25 原始 raw 已不在对应目录，PNG 是保留的全量展示副本，不能从评分重建。4090 图库已删除；需要人工审阅时从 Z 盘读取。V19/V20/V21/V24 的相应图库可从仍保留的 raw 导出，未列入这一批冷备。
