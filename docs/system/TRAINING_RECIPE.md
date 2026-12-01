# CLEAVE V35 Final 训练配方与资产来历

> 2026-12-01 文档整理：本文保留2026-11-29对V35冻结配方和资产的核验快照，不表示后续训练队列或远端资产的实时状态。训练入口与R5配置的后续调用约定以各自文档和实际运行manifest为准。标记“本地工作副本”的源码尚待独立代码提交整合，不作为新克隆可直接运行的链接。

更新：2026-11-29。本文讲当前冻结的闭集 E/P 双核如何训练、依赖什么数据，以及这些数据是怎样从上游资产逐步变出来的。主依据是训练入口、最终 checkpoint 的内嵌配置/shape，以及 [Final 系统与复现说明](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)、[E-Core 证据](../performance-final/01_E_CORE.md) 和 [P-Core 证据](../performance-final/02_P_CORE.md)。R4 是另外进行的训练配方探索，不是 Final。

仓库现行 JSON 训练调用方式见[统一入口说明](../1130/README.md)：`python train.py --config <json>`。P scratch 训练从随机 step 0 开始；C2 是已经训练好的对照权重。此文记录的模型配方与入口配置分别描述算法和调用方式。

## 先看结论：为什么看起来复杂，重训最少要做什么

复杂主要来自两条不同任务路径需要的监督不同：E 学“源图到给定强度编辑结果”的直接映射，P 学从噪声连续流到真实目标 latent 的速度场。训练前还必须把图像身份、五派划分、同一 latent 坐标、内容条件 Q32、风格条件 K8 和结构/亮度先验对齐。V22 教师、V19 foundation 与 Pool C 是历史上游制作这些训练样本和统计量的离线工序；它们很重，但不会在每次 E/P 更新时运行。

如果可信的检查点和预制资产都已齐全，最少不是重跑整条研究史，而是：①准备 A0 编码器、S10 解码器、固定训练池和 test750；②按训练池构建 E/P 实际读取的 C64/Y16、Q32、417-D 风格条件、Y/C 先验以及 Pool C；③各自按 E 2800 步和 P 3500 步配方训练并保存 EMA；④用固定 test750 和独立裁判评估。已有最终 E/P checkpoint 时，部署不需要重跑训练、V22 教师，也不要求同时执行两个核心。

```mermaid
flowchart LR
  A[艺术微调 A0 encoder] --> L[scaled latent 与结构缓存]
  S[S10 decoder] --> L
  L --> B[V18 train 4400 / holdout 300 / test750]
  B --> F[V19 fiber 与 Y/C priors]
  F --> T[V22 离线 hiC / hiS 教师池]
  B --> Q[V32 Stiefel Q32 与 K8 / raw stats]
  T --> E[E-Core 2800 EMA]
  B --> C[Pool C: 1200 真实端点及控制]
  Q --> P[P-Core C2 3500 EMA]
  C --> P
  E --> EW[冻结 E EMA]
  P --> PW[冻结 P EMA]
```

## 最终模型与训练配方

| 核心 | 最终权重与实测配置 | 目标、优化与 EMA | 关键区分 |
|---|---|---|---|
| E-Core | `ECore_NoDINO_final.pt`；11,131,268 参数，`arch=unet`，step 2800；checkpoint 含 EMA、`raw_stats [5,417]`、P_Y/P_C/mu_c/std_c | AdamW G，LR 4.5e-4、betas (.5,.99)、weight decay 1.5e-4；判别器 AdamW LR 2e-4、weight decay 1e-4，betas (.5,.99)；effective batch 96，micro 32，pixel micro 4；EMA β=.994。原训练配置另含 D 的 hinge 对抗目标；不应抄 R4 的无 GAN 设置 | E 在在线前向和目标函数中不提取或计算 DINO。训练 latent 与部分上游缓存仍继承 DINO 时代的数据生产血缘。 |
| P-Core C2 | `C2_44m_q32_final.pt`；44,540,532 参数，step 3500；`base_dim=208, u_dim=417, cond_dim=384, style_mode=k8, analytic_mode=A0, use_adapter=false` | AdamW，LR 3e-4、betas (.9,.99)、weight decay 1e-4；batch 128，24GB 4090 默认 micro 64×2；LR 200 步 warmup，再 cosine 到 2e-5；EMA β=.996，clip norm 1.0。checkpoint 记录 `step=3500`、训练 44.34 分钟，峰值 7.248GB | 主 FM 目标是无条件噪声端到真实 latent 的速度场，不是 V22 生成图的端点回归。P 的 `nodino=true` 表示在线不运行 DINO；Q32/K8 的旧缓存则由 DINO 母线迁移而来。 |

数值来源：E 默认值在 train_ecore_nodino.py（`exp/v32_nodino/train_ecore_nodino.py`，本地工作副本），Final checkpoint 元数据在其远端权重；P 来源于 [`train_common.py`](../../exp/v34_frontier/train_common.py)、[`stage_c_capacity.py`](../../exp/v34_frontier/stage_c_capacity.py) 和 Final checkpoint。两份 checkpoint 都在 `ssh 4090:/root/Workspace/WEAVE` 只读核对过；本机未对它们运行训练或质量评估。

E 的数据项从 `pool_V22_clean.pt` 抽样：训练池的 source latent 配对两个监督端点 hiC/hiS。2-tier 按强度构造目标：source→hiC 的低段与 hiC→hiS 的高段插值；同派任务的目标覆盖为 source。E 直接接收 source、C64、Q32、目标类别、强度、统计先验和随机噪声，预测目标 latent；这里不采样 FM 时间，也不回归速度。基础 latent loss 是按强度放宽的 Smooth-L1（β=.06）加 0.20 权重的三方向 Haar 高频项。每步仅 pixel micro（4 张）解码 RGB，加入系数 .38 的感知/结构辅助损失：冻结 S10、VGG、Oklab、ConvNeXt 与 Haar 特征路径计算端点/结构损失；结构项保护源几何/亮度。对抗项按训练日程渐入，使用条件 Patch 判别器。DINO、CSD、CLIP、LPIPS 不是 E 的在线损失。这个原始 GAN 配方来自训练器默认配置和 Final 训练记录；R4 warm-start 参数不能反推或覆盖它。

P 每更新由 109 个五派真实自配对和 19 个 Pool C 目标组成。生成连续 strength / tier target 后，以高斯噪声 `z0` 与 target `z1` 组成 `zt=(1−tau)z0+tau z1`，回归 `z1−z0` 的 Pseudo-Huber velocity（δ=.05）；另加亮度 `Y16` 一致性项（系数 .10）。每偶数步从按既定顺序拼接的 batch 前部取最多 6 个高 tau、非内容 dropout 样本，计算冻结 S10 解码器上的 VGG/Oklab/ConvNeXt/Haar 端点 Patch-SWD；按梯度范数将稀疏像素梯度限制在主项的 25% 目标（最大放大 2 倍），然后合并并 clip 到 1.0。它不是每个样本都有的 RGB loss。

### P-Core 的终点为真实训练图；教师用于构池和 E 监督

V22 的 hiC/hiS 是 7500 个五画派条件任务的离线教师端点，来源为 V22 Peak1500 教师（见 [`phase3_4_5.py`](../../exp/v28_unified/phase3_4_5.py) 和 [`teacher_routes.py`](../../exp/v28_unified/teacher_routes.py)）。但最终 P 的普通训练终点 `z1` 是清洁 train_4400 latent（109/128 自配对）或 Pool C 的真实 `z_real`（19/128），不是教师输出。教师两端点直接供 E 做两段插值监督；Pool C 的 `z_syn` 提供合成输入，`z_real` 才是 P 的训练 target。

V22 教师构建时使用 DINO、V19 fiber、既有 V22/更早的 V20/V21/V27 权重及 KNN bank。它属于离线 teacher provenance，不能据此说 E/P 在线用了 DINO，也不能说冻结的 C2 是用 hiC/hiS 蒸馏出来的。

## 从上游图像到训练可读张量

### 1. A0、S10 与 V18 数据池

A0 是艺术数据微调的 AutoencoderKL encoder 端资产，metadata 指向 `WEAVE_VAE/runs_vae/A0/final_diffusers_vae`；本地导出 `runs/a0/a0_encoder_only.pt` 形状/配置可确认 scaling factor 为 .18215。对 512×512 RGB，输入先归一化到 [-1,1]，encoder 与 quant_conv 输出 posterior mean，乘 .18215 后保存为 `z [4,64,64]`。E/P 冻结 A0，不在各自训练中更新它。训练 pool 的初始 latent 经历史缓存输入，实际缓存来源需按当时的资产 manifest 溯源，不能假定每条历史 latent 都是由现存 encoder 文件重新生成。

S10 是 A0 配对剪枝 decoder 的训练产物：结构化通道剪枝后，以真实 WikiArt 重建图像做 L1 与 .5×LPIPS@512 恢复，冻结 encoder，训练 decoder 与 PQC；干净训练池记录为 78,661 张。详见[历史 S10 全链](../archive/historical/vae/01_S10_TRAINING_FULL.md)。本次源代码中可查到 S10 训练入口与历史数据协议，但不据残留脚本提供未经核验的一键复训命令。系统消费的是 `decode_s10(z_scaled)`：内部除以 .18215，并通过 checkpoint PQC 恰好一次。S10 用来产生 V18/V32/CNX/RGB critic 特征、离线教师选择和最终输出，不是 A0 的联合训练目标。

V18 [`style_bank.py`](../../exp/v18/style_bank.py) 把清洁平衡 latent 池变成共同训练缓存。上游每派按 canonical ID 去重、排除 test750 source 与 reference，再按 ID 的 md5 分层选择每派 880 train、60 holdout，因此共 4400/300；test750 固定为 150 源图各对五目标派，共 750 行（Cross600 + Same150）。test750 不是训练样本。V18 每个 split 用 S10 解码，再抽取结构 `c_64 [N,4,64,64]`、灰度亮度 `y_64 [N,1,64,64]` 和历史白化 DINO `dino_16 [N,384,16,16]`；从 z 与 y 拟合亮度线性投影 w/b。test cache 含 `c_64` 与 `dino_16`。实测远端 cache：train z `[4400,4,64,64] float32`、c/y/DINO 均 FP16；holdout 300；test c/DINO `[750,...]` FP16。其磁盘生成入口是 [`build_or_load_ccf_cache`](../../exp/v18/style_bank.py)。原始 latent pool 的完整生产命令依赖上游 cache 与图像路径，当前工作树不能单独保证重建；不在此拼造命令。

### 2. V19 foundation：投影与先验的历史母线

[`build_or_load_v19_foundation`](../../exp/v19/fiber_duality.py) 以 V18 train/holdout/test cache 和冻结 S10 提取颜色 fiber、DINO RGB moments、VGG 描述子；训练 StyleFiberEncoder 与 VGG critic head，并由训练 latent 拟合亮度/色度正交基及逐派色度均值、标准差、协方差。远端 `v19_foundation.pt` 实测 `tr_fib [4400,795] FP16`、`ho_fib [300,795]`、`test750_fib [750,795]`；先验含 `P_Y/P_C [4,4]`、`mu_c/std_c [5,4,1,1]`、`cov_c [5,4,4]`。同一特征坐标里 `795=27 Oklab + 768 DINO moments`；V32 K8 的 417 维则是另一组 CNX 特征，不可把两种 fiber 当同一张量。

V19 的 fiber encoder、VGG head、投影和色度先验为 V20/V22 教师系统及 A3 颜色先验提供基础。最终 E 使用 V32 的 417-D `raw_stats`，而不是把 V19 的 795-D fiber 作为在线 style vector；最终 P 读取 CNX K8 417-D。P 的训练起点 `analytic_mode=A0`，不在训练前向中调用 E 生成 bridge。冻结后的生产 A3 会用 P_Y/P_C、逐派色度统计解析输入起点；这与 P 训练标签中的“analytic_mode=A0”不是同一个 A0 encoder 名称或运行功能。

### 3. Teacher pool 与 Pool C

V22 clean pool 生产者是 [`build_pool_v22_clean`](../../exp/v28_unified/phase3_4_5.py)。它从 train_4400 每派抽 300 个 source，共 1500 个 source × 五个目标派=7500 对。Same1500 个位置保留 source latent 作 hiC/hiS 恒等；cross6000 由 V22CleanTeacher 对同一 source/noise 产生 hiC、hiS 两个固定端点。文件字段 `src/tid [7500] int64`、`same [7500] bool`、`hiC/hiS [7500,4,64,64] FP16`；实测约 492 MB。此池供 E 2-tier supervision 使用，也被其他历史学生训练读取。

Pool C [`build_t3_pool`](../../exp/v28_unified/t3_reverse.py) 从 train_4400 的 ER 与 Ukiyo-e 各 880 个真实画作候选开始；以合成中间画派生成的 `z_syn` 与真实端点几何误差筛选，每派保留 600，共 1200。每项保留 real image index、目标 sid、`z_syn`、对应真实 `z_real`、真实 S10 图提取的 `c_64/q_32/d_16/y_64`、`fib_syn [795]`、合成输入出发的同目标前向 teacher control `z_fwd`、同派错配 `z_shuf` 及灰度/Lcn误差。大多数 latent/condition 特征为 FP16，索引为 int64，误差为 FP32。P 读取真实 `z_real`、真实图对应 Q32/Y16 和索引；R4 才有选项将额外原图 RGB target/cache 接进特定探索损失。Pool C 的离线建池会用 DINO 与教师评分；最终 C2 对其训练消费的 P-Core 前向不运行 DINO。

### 4. CNX Stiefel Q32 与 K8：内容、风格两套张量

build_cnx_assets.py（`exp/v32_nodino/build_cnx_assets.py`，本地工作副本） 重新解码 V18 train/holdout/test latent，冻结 ImageNet ConvNeXt-Tiny Stage 3。**内容支路**先转灰度、缩至 256，再提取 `cnx_gray [N,384,16,16]`。Stiefel 投影矩阵 `W_stiefel_cnx [384,32]` 仅用 train_4400 灰度空间特征中心化后 SVD 拟合，投影成 `q32 [N,32,16,16]`（缓存 FP16，W FP32）。Stiefel 的用途是给 E/P 提供经极分解的空间内容条件，并降低 Gram 通道相关，不是用灰度图拟合 K8，也不是普通逐维 PCA whitening。

不要混淆 P3 的 `pca32` 比较臂：那是对空间表征做普通 PCA 的消融；Final Q32 是 ConvNeXt 灰度特征 + Stiefel frame。`test750` Q32 对应测试 source 顺序而含 750 行。V32 实测 Gram 最大 identity error 约 1.95e-4。

**风格支路**独立从 S10 RGB 解码图提取 Oklab 27 + Haar 6 + RGB ConvNeXt Stage3 全局均值 384，即 417 维。用 train_4400 的特征均值/标准差归一化，再沿用历史 V20 `core_idx_per_style`（每派 180 个 core）做每派 K=8 子模态聚类。K8 资产含 `norm_417_all [4400,417] FP16`、`sub_raw417 [5,8,417] FP32`、`sub_scene [5,8,6144] FP16`、示例 scaled latent `[5,8,4,64,64] FP16` 以及每派 core180 索引；未保存原八簇的逐样本 labels。E `raw_stats [5,417]` 是每派抽样特征归一化后的汇总条件统计；E/P 训练/推理据类别与源场景路由风格向量。P 每样本多数用归一化实例 417-D style vector，约四分之三概率；其余用同派 K8 centroid。E 用逐派 raw stats。

当前 core180 索引与 V20 来源逐项一致；普通 Final 推理和 E/P 调参所读的原 bank 完整可用。单独缺失的是 R4 A3 K8-hard/shrunk 重建所需的原簇 labels 或可证明重建它们的全精度特征。现有 FP16 特征重新聚类没有通过原中心/场景均值复原检查，因此不能声称得到原 membership。若另建一套新 bank，必须独立命名、保存 labels/ID/随机种子，并作为新条件做控制评测，不能替换原 bank。

## 在线损失、离线教师与评测裁判的边界

| 组件/工具 | 训练在线用途 | 离线或评测用途 |
|---|---|---|
| DINO | Final E/P 更新不提取 DINO、不使用 DINO 损失 | V18/V19/V22 teacher 与候选筛选有 DINO 血缘；V18/V19 缓存内含 DINO；固定测试评估的 DINO-C/S 是冻结裁判 |
| VGG / Oklab / Haar | E 图像辅助项；P 仅稀疏高-t endpoint SWD | 离线候选排序/分析也会使用 |
| ConvNeXt | E 图像辅助项与 P 稀疏 Patch-SWD 的冻结特征；Q32/K8 预处理 | 最终生产 CNX 条件提取；它不是 DINO 裁判 |
| CSD、LPIPS、CLIP、DINO-C/S | 不在最终 E/P 在线优化目标中 | 只作 test750/holdout 质量裁判；用于报告 Top-1、内容、风格等指标 |
| A3 | 不训练；C2 `analytic_mode=A0` | 冻结 P 起点解析/调度时使用的 latent 亮度/色度统计变换 |

训练器里的 `DINO` 概念可能来自文件名 `NoDINO`，意思是在线网络与损失无 DINO；不表示所有资产从未用过 DINO。反过来，eval 用冻结 DINO 判分也不代表 DINO 参与反向传播。判断“是否用 DINO”应问具体训练更新所调用的计算路径。

## 最终系统调用链与 R4 区别

部署 RGB→RGB 的共享前端是：RGB → 冻结艺术 encoder A0（posterior mean × .18215）→ C64/Y 条件与灰度 CNX/Stiefel Q32 → 目标风格 CNX/K8 条件。高内容请求可以走 E 单步输出并用 S10B 解码；重绘请求可将 E 作为草稿/起点分析输入 A3，再由 P 做条件生成轨迹，最终 S10B 解码。任务档位、CFG、积分器和是否启用 E 草稿由部署调度决定；不是训练时每个样本都跑 E→A3→P。S10 解码器文件包含 post_quant_conv，使用 `decode_s10` 避免漏除缩放系数或 PQC 重复。

这条在线推理链与“V22 离线 teacher 生成 hiC/hiS → E 学两端点之间的编辑映射 / Pool C 生成并审核真实端点 → P 对真实终点做 FM”的训练链职责不同。教师和评测裁判不在常规推理中；A3 是解析变换而不是额外模型。

| R4 探索项 | 当前解释 |
|---|---|
| 初始化 | R4 continuation 候选从现役 E `ECore_NoDINO_final.pt` 或 P `C2_44m_q32_final.pt` 的 EMA warm-start，再创建新 optimizer；不是原训练 optimizer state 的精确续跑。现行 JSON P scratch 入口从随机 step 0 开始；只有 R4 中断后 resume 才恢复该 R4 臂自己的 optimizer/RNG/EMA 状态。 |
| 训练长度 | 当前原版 R4 配置是 E 500 / P 600 exploratory updates；不是 E 2800 / P 3500 的 Final 配方复训。 |
| P 的额外设置 | 候选含 full-batch Y16、分层 SWD 取样、Jacobian 补偿、Pool C target 变化、25 步零 LR optimizer moment burn-in、warmup/schedule 等；16 小时矩阵仍属研究探索，不代表胜出。 |
| E 的额外设置 | 候选可关闭/重加 GAN、改变 pixel gradient cap、端点中间纹理目标及 warmup/burn-in 等；不是 Final 的 GAN 原训参数。 |
| 结论 | 截至本文所据的源码/状态，R4 候选尚在探索，不是已采纳配方；`r4_config.json` 和 `r4_original.json` 不能倒灌为 V35 训练配置。 |

R4 细节以[当前执行记录](optimization/training/R4_1_IMPLEMENTATION.md)、[原方案覆盖审计](maintenance/R4_MATRIX.md)、[原版行为回退 JSON](optimization/training/r4_original.json)为准。原始资产路径与本机是否存在也须区分：远端 4090 当次检查确认 V18、V19、V22 Pool、Pool C、E/P checkpoint、V32 CNX 三项缓存、A0 encoder 与 S10 decoder 均存在。`CUDA_VISIBLE_DEVICES` 置空后使用服务器 `/opt/conda/envs/cu121/bin/python` 读取 checkpoint 元数据和张量 shape，没有启动 GPU 计算。另有 [`cleanup.md`](../../cleanup.md) 列出的本地热资产与哈希；远端存在不代表本机也有副本。

## 源码与事实边界

关键生产者：[V18 cache](../../exp/v18/style_bank.py)、[V19 foundation](../../exp/v19/fiber_duality.py)、[V22 teacher pool](../../exp/v28_unified/phase3_4_5.py)、[T3/Pool C](../../exp/v28_unified/t3_reverse.py)、V32 CNX assets（`exp/v32_nodino/build_cnx_assets.py`，本地工作副本）、E trainer（`exp/v32_nodino/train_ecore_nodino.py`，本地工作副本）、[P stage C](../../exp/v34_frontier/stage_c_capacity.py)、[P trainer](../../exp/v34_frontier/train_common.py)。端到端资产缺口、A0 输入域边界、训练/部署和审计口径见 [Final 系统与复现 §2、§7–8](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。本文未对 A0 上游微调轨迹、已缺失历史生成脚本或缓存上游 id 做推测；如果历史生产者命令不在工作树内，则应以 checkpoint metadata、pool manifest、训练日志或原始资产档案为证，而不是提供一个看似可直接运行的假命令。
