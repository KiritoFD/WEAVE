# WEAVE 缓存用途与清理判断

> 全盘文件元数据快照：2026-11-30 04:07 CST；评分与 R4 读取关系核对：2026-11-30 10:30 CST。共检查 38,210 个模型/张量文件、101 个 run root、1,065 个缓存/raw 目录、173 个代表 tensor schema。只读取 stat、小 JSON 和 CPU mmap shape/dtype；不做内容 hash、不启动 CUDA。

本页区分缓存对当前 R4 的作用和历史复现实验价值。旧版本目录仍可能是现役训练输入；raw 结果则可能没有运行时依赖，但仍有已测指标或论文证据价值。当前删除数为 **0**，所有处置先列为提案。

逐文件用途、主线读取、生成脚本、measured 结果和建议处置见 [cache_disposition.csv](data/cache_disposition.csv)；可机读清单见 [cache_cleanup_plan.json](data/cache_cleanup_plan.json)。台账共 **39,266 行**：38,212 个精确文件行、1,054 个目录汇总行。1,065 个 raw/cache 目录中 1,030 个找到评分 JSON，35 个暂未匹配，其中两个未测 raw arm 单独标记。

## 决策口径

| 分类 | 适用情况 | 处理 |
|---|---|---|
| 核心保留 | 当前 R4 train/eval/inference 显式读取，或支撑最终 P/E 权重条件 | 保留 |
| 历史实验/训练复现 | 旧臂的 teacher endpoint、真实/乱配 pairs、模型特征或 checkpoint 输入 | 不因版本旧而删除；先留训练复现资产 |
| 可重建候选 | 可由保留原图、任务表、权重和代码重算，且没有活动主线读取 | 精确列入候选，执行前仍核对脚本引用 |
| 评分完整的 raw | `batch_*.pt` 含 RGB+latent，配套有 750 任务 measured | 先留 measured/meta/selected 图；普通 sweep raw 可释放 |
| holdout/calib | 独立泛化评估或参数选择数据 | 保留，不与 ordinary test raw 混算 |
| 预训练权重 | Transformers/VAE backbone 下载资产 | 本地或离线备份真实可加载之前，不删除 |

## R4 主线仍读的缓存

这些文件或目录被配置/代码直接引用，不能因名字叫 cache 就清：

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

R4 训练目录 `runs/r4_recipe_tuning/**`、条件缓存、校准与运行中评价输出全部活动保护。R4 队列结束并写好完成状态前，不列入清理候选。

## 旧训练缓存和 pool

| 路径 | 大小 | 文件内容 | 主线/未来用途 | 判断 |
|---|---:|---|---|---|
| `runs/v18/cache/b4_ld4plus_pairs_5k.pt` | 约 0.56 GiB | 5000 条 V18 B4/LD4+ source-target teacher endpoints。 | R4 当前用 Pool C/V22_clean；V18 B4 复现实验会用。 | 留历史 teacher 监督。若彻底关闭 B4 复现，再考虑冷备后删除。 |
| `runs/v18/cache/pool_manifest.json` | 极小 | V18 pool 的 split、源 ID、配方记录。 | provenance 和 pool 重建。 | 保留。 |
| `runs/v19/cache/v19_sweet_pairs_hybrid_500.pt` | 极小 | V19 hybrid 500 pairs 与 endpoint。 | R4 不读；V19 训练复现。 | 保留历史监督对。 |
| `runs/v20/cache/core_knn_bank.pt` | 0.034 GiB | K8 core indices/submode/exemplar feature bank。 | V32 builder、V29 audit、R4 K8 identity audit 仍会检查。 | 保留。 |
| `runs/v20/cache/vivid_submode_bank.pt` | 0.034 GiB | vivid submode prototypes 与 exemplar tokens。 | 当前 R4 不读；旧 V20 solver。 | **可重建候选**，先检查有无继续 V20 服务任务。 |
| `runs/v20/cache/flash_distill_pairs_core.pt` | 0.076 GiB | 2500 条 Flash student teacher pairs。 | 当前 R4 不读；V20 Flash 重训输入。 | 留训练复现；它是监督目标，不是普通特征 cache。 |
| `runs/v20/cache/t4_latents_750.pt` | 0.023 GiB | 固定 T4 的 750 endpoint latents。 | V26/V22 decoder 对照有复用价值。 | 留论文输入。 |
| `runs/v22/cache/t4_latents_750.pt` | 0.023 GiB | V22 目录下 T4 750 latent 副本。 | 当前无直接主线读取。 | **重复副本候选**；执行前对照任务序列和来源，未证实相同前不删。 |
| `runs/v24/cache` | 0.675 GiB | V24 p0 latents、CNX features、M5 bridge pairs、reference teacher pairs。 | R4 不读；V24 One-shot/reference teacher 复现。 | teacher pairs 留历史；普通 features/latent 可在关闭 V24 重跑后删。 |
| `runs/v25/cache/train_latents_4400.pt` | 0.684 GiB | V25 训练 latent 的单独副本。 | R4 从 V18 pool 读取。 | **可重建可删**：来源是 V18 z，但先确认 V25 任务归档。 |
| `runs/v25/cache/ref_feats/` | 2.794 GiB | 1778 个 ref-keyed reference encoder 特征文件。 | V25 reference inference 用，R4 不读。 | **可重建可删**：固定 reference 图片和 encoder 可重算；关闭 V25 inference 后释放。 |
| `runs/v25/cache/*teacher*` | 余量 | 多版本 reference teacher pair/endpoints。 | R4 不读；V25 方法复现。 | 留监督数据；确认路线冻结后转冷备。 |
| `runs/v26/cache/l1_teacher_v22dual_crossstyle.pt` | 0.983 GiB | V22Dual cross-style teacher 输出 latent。 | R4 不读；V26 L1/因果审计。 | 留历史 teacher endpoint。 |
| `runs/v26/cache/sd0_vae_full/` | 0.312 GiB | SD0 VAE safetensors 和配置。 | R4 用 S10/现役 backbone，不读取；V26 解码器对照需要。 | 先验证本地或离线备份可真实加载；之后可只删除远端副本。 |
| `runs/v27_mainline/cache` | 1.882 GiB | cheap anchors、dir1 teacher endpoint 和 Part Bank。 | R4 不读；V27 stage2 蒸馏重训。 | teacher input 留历史复现。 |
| `runs/v27_mainline/prism1_unified/cache` | 0.536 GiB | 23 个统一学生 teacher-condition 输出切片。 | R4 不读；V27 student 重训。 | teacher targets 计算成本高，留历史复现。 |
| `runs/v28_unified/cache/pure_train_subschool_bank_k12.pt` | 0.091 GiB | K12 train-only exemplar 的 VGG/CNX/Q32/Oklab/Haar features。 | 只给 TTO ablation 使用，R4 默认不用。 | **可重建可删候选**。 |
| `runs/v29_biglittle/cache` | 0.028 GiB | E latent 与 4400×417 RGB-DINO K8 bank。 | R4 使用 CNX417 而不是这个 RGB-DINO bank；V29 复现读取。 | 留旧实验，明确与 V32 bank 不同。 |
| `runs/v30_decoupled/cache/v30_edge_interior_cache.pt` | 0.003 GiB | 4400 条 edge/inside energy 与路由。 | R4 不读；V30 p12 builder。 | **可重建可删候选**，有 V18/V21/Pool C 来源。 |
| `runs/v31_editflow/cache` | 1.757 GiB | 五画派 Pool C 和 RCSM region bank。 | R4 不读；V31 EditFlow/NeutralBridge 训练。 | 留历史监督复现。 |
| `runs/v33_semantic_control/cache` | 1.346 GiB | Q64/hi32、routing/energy、perturbation features。 | R4 不读；V33 六臂消融重建。 | **可重建候选**；arm_report/measured 已记录结果。 |
| `runs/v35_final/cache/content_ablation_reps.pt` | 0.249 GiB | train-only content ablation representatives。 | R4 不读；V35 ablation。 | **可重建可删候选**，先保留报告和生成代码。 |

## V28 pool 分片

分片不都是主训练数据。R4 读聚合的 `pool_C.pt` 和 `pool_V22_clean.pt`，V28 构建脚本用 shard 断点续跑。磁盘账面分片约 3.02 GiB：

| 路径 | 大小 | 内容 | 现在能否删除 |
|---|---:|---|---|
| `runs/v28_unified/pools/shards_pool_A/` | 1.100 GiB | 24 个 T1/T4 Pool A teacher shards。 | Pool A 聚合文件已有 7500 rows 和 recipe_hash；shard 可删，但会失去 builder 断点续跑。 |
| `runs/v28_unified/pools/shards_pool_B/` | 0.551 GiB | 24 个 T2 Pool B teacher shards。 | 先检查 pool_B 记录完整且 recipe_hash 匹配，再删。 |
| `runs/v28_unified/pools/shards_pool_C/` | 0.054 GiB | 7 个 Pool C synthetic endpoint shards。 | 完整 1200-row Pool C 已有；shard 可删，pool_C 本体必须留给 R4。 |
| `runs/v28_unified/pools/shards_pool_V22_clean/` | 0.367 GiB | 24 个 V22_clean endpoint shards。 | 聚合池是 R4 E 训练输入；shard 只供构建恢复，完整性确认后可删。 |

## 已评分 raw 输出

raw batch 文件结构一般为 `ids`、`rgb_u8 [N,3,512,512]`、`z_final [N,4,64,64]`。图片/latent 能用保留 checkpoint、任务 seed 和 S10 再生成；**逐任务 measured scores、meta、任务 manifest、特别的 teacher/真实配对关系和代表图不能随 raw 一起丢**。

评分检查匹配了 1,030 个 raw 目录。历史臂通常配 test750 Cross600+Same150；V35 `calib/raw` 中 40 个臂属于 300-task 参数校准，不是正式 test750。暂缓两个已确认的未匹配 raw：`runs/v27_mainline/raw/D1_2_g10_rk2_4`、`runs/v31_editflow/raw/A3_PStar_RegionalCorr_a50_s075`。其余 33 个未匹配项属于 cache/pools/其他结构目录，已记录用途，不按 missing score 判断。

| 路径 | raw 大小 | 已测目录 | 初步决定 |
|---|---:|---:|---|
| `runs/sparse16_cleave_16h/raw` | ~~103.07 GiB~~ 已释放 | 180/180 有 750 任务分数 | 2026-11-30 已删除 17,100 个 batch/meta 文件，释放分配块 110,675,312,640 bytes；measured、latents、traces、state、REPORT、DECISIONS 和 frontier 均保留。执行记录见 [sparse16_raw_deletion.json](data/sparse16_raw_deletion.json)。 |
| `runs/v35_final/raw` | 146.07 GiB | 286 个普通目录外另有 calib/holdout 特殊集合 | P8/P9、正式 final、P5 过峰曲线、wrong-target 和 decoder 对照先留；普通扫参输出可按 paper/report 引用逐臂筛掉。 |
| `runs/v34_frontier/raw` | 38.93 GiB | 74/74 已配测量 | D_merged_winner、A3、capacity frontiers、wrong-target 留代表；普通 s-level sweep 可删。 |
| `runs/v33_semantic_control/raw` | 32.63 GiB | 57/57 已配测量 | 每臂代表端点和 wrong-id 需留；冗余 tau/config sweep 的 RGB+latent 可释放。 |
| `runs/v32_nodino/raw` | 22.32 GiB | 39/39 已配测量 | E/P winners、K8/Q32 控制和 wrong-id 证据留；其余旧诊断图片可删。 |
| `runs/v31_editflow/raw` | 22.90 GiB | 38/39 有评分 | 保留代表正负例；1 个未评分目录暂缓，其余可按 measured 清理。 |
| `runs/v30_decoupled/raw` | 11.45 GiB | 20/20 有评分 | B0/B1/B2/B3 核心对照保一组图；同臂多强度重复输出可删。 |
| `runs/v27_mainline/raw` | 46.60 GiB | 81/82 有评分 | teacher/aligned/shuffled 和 sharp bridge 是核心因果证据；其余普通 sweep 可删。 |
| `runs/v19`–`runs/v27/raw` 历史目录 | 余下约 100+ GiB | 绝大多数有旧评测 JSON | 留已发表/主结论基线、wrong labels 和论文样图；普通重复 sweeps 冷备后删除。 |

Sparse16 raw 的 **103.07 GiB 已实删**。剩余历史普通 sweep raw 粗略约 382.94 GiB；包含 selected 模型、因果对照、论文图示和脚本引用，不能当作安全可删量，也未进入删除路径。下一批先按具体 arm 留少量代表图和关键对照，再生成精确文件清单。缓存计划 `execute_file_paths` 仍为空；除 Sparse16 外没有删除 cache/raw。

## Measured、calib 和 holdout

`measured/` 保存每个任务的裁判 features/eval/summary，记录 Top-1、内容、风格、LPIPS、Wrong Target 和 source-cluster CI。保留 measured 会保住可报告指标，但不能替代少数原图样例和 teacher pairing 证据。优先把测量结果压缩打包备份；不要把 146 个 V29 features tensor 或 V35 per-task JSON 当成可再生图片。

- `runs/v35_final/calib`：P6 train-calib 300 tasks 和校准参数证据，保留。
- `runs/v34_frontier/holdout`、`runs/v35_final/holdout`：独立作品/seed holdout task spec、RGB/latent 和 measured，保留。
- `runs/v29_biglittle/measured`、`runs/v34_frontier/measured`、`runs/v35_final/measured`：报告所用逐任务裁判结果，保留或做本地冷备份后再考虑远端移除。
- `runs/v27_mainline/raw/followup_*`：aligned/shuffled/teacher 与时钟/起点干预配对；保留每个条件的指标和代表图，普通完整 batch 可删除。

## 完整逐文件清单

[cache_disposition.csv](data/cache_disposition.csv) 对每个 raw 文件记录其目录、大小、评分路径、任务量、推荐去留和需要检查的下游脚本；对 cache/pool 同样列出 exact path、来源、主线读取、建议和理由。目录汇总行便于空间汇总，但不能作为删除指令。

机器清理提案状态 `PROPOSED_ONLY_NOT_EXECUTED`，删除执行路径目前为空。[preview_cache_cleanup.py](scripts/preview_cache_cleanup.py) 默认只读，只允许未来在计划状态改为 `APPROVED_FOR_EXECUTION` 并填入逐文件路径后运行；不支持目录递归删除，并会核对 inode、mtime、逻辑大小、分配块、硬链接数和保护路径。当前运行的 R4 文件不会进入清理清单。
