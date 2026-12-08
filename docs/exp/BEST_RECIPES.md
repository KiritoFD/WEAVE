# CLEAVE 当前配方与候选决策

> **R6.3状态更正（2026-12-08）**：计划文件含2026-12-04 22:19历史执行增补；该记录所链接的结果报告与raw尚未在当前checkout独立核验，以下“计划”表示未完成本次独立验收，不表示完全没有历史运行记录。当前消融状态见[消融进度](../ablation/progress.md)。

本文是配方摘要入口。生产配方字段的完整考据见 [E-Core 训练记录](../system/final/01_E_CORE.md)、[P-Core 训练记录](../system/final/02_P_CORE.md) 和 [系统、推理与复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)。训练工作区、资产清单与远端运行不能仅凭本文推定可复现。

## 版本身份

| 版本 | E-Core | P-Core | 判定依据 |
|---|---|---|---|
| Production | V35 Final `ECore_NoDINO_final.pt`，11,131,268 参数，2,800 更新，EMA β=.994 | V35 C2 `C2_44m_q32_final.pt`，44,540,532 参数，3,500 更新，EMA β=.996 | 当前论文采用的闭集权重；R3 审计与固定 Test750 结果未授权 R6 替换。完整加载资产和缺失缓存见系统合同 §8。 |
| Best observed | seed42 R6.1 中 `E001` 在 λ=.75 的指定 EMA 下 Q=6.41424，Top-1=39.67%；`E101` 的 Top-1=45.83%，Q 低于 E111 | seed42 R6.1 的 P 变体按目标选指标；`P_y16_micro` 在 s=1.00 的 Q=5.54827，`P2500` 的 Top-1=62.67% | 这些不是新的全谱生产模型排名。单 seed、closed-set Test750 点估计，训练臂及指标工作点不同。参见 [R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)。 |
| Recommended next | 以 R6.1 E111 为候选监督消融对照，暂不以 GAN-only 单项 Q 胜出替代 Production E。若继续开展独立 seed 研究，先重现 Moments+GSS+GAN 主臂及一个预注册最小损失对照。 | 固定 2,800 与 3,500 更新周期作配方验证，训练独立 seed，保持现役模型、强度和源级保留集同时报告。若目标是纯 latent 成本对照，P111 和 SWD-off 仅作候选，不进入部署。 | 这是基于现有证据的研究建议，未运行，也不产生 stop policy。R6.1 的子集 2,800-step oracle 不能作为在线早停。 |

## E-Core Production 配方

| 字段 | 已核对设置 |
|---|---|
| 模型 | `UnifiedHybridUNet(stats_dim=417)`，11,131,268 trainable parameters；训练至 2,800 更新，发布权重为 EMA β=.994。 |
| 数据 | 每个五类画派 880 张训练画作，共 `train_4400`；7,500 行 V22 teacher pool，包含 6,000 Cross 与 1,500 Same 条目。2026-12-04文件核查确认V18、V19、V22 clean pool与Pool C已在当前工作区，详见最新[资产清单](../reproduction/ASSET_MANIFEST.md)。 |
| 目标 | strength λ 覆盖 identity、source→hiC 与 hiC→hiS 两个 teacher endpoint；终点不是 P 训练中的纯真实 latent 目标。训练 teacher pool 有 DINO 血缘，学生活动前向不使用 DINO，不等同整个监督祖先从未使用 DINO。 |
| 主 latent 损失 | Huber β=.06 与 0.20 权重三方向 Haar 高频项。 |
| RGB 与判别目标 | 系数 .38 的像素子集冻结 S10 / VGG / Oklab / ConvNeXt / Haar 感知与结构路径，其中 Production E 保留 VGG 与 ConvNeXt/RGB Patch-SWD；另加条件 Patch 判别器 hinge 目标。具体渐入曲线见 `01_E_CORE.md`。每步 pixel micro 为 4 张，不能将其描述成全有效 batch 都解码。R6.1 E 候选臂关闭 Patch-SWD，不代表 Production E 关闭。 |
| 优化 | AdamW Generator LR 4.5e-4、betas (.5,.99)、weight decay 1.5e-4；Discriminator LR 2e-4、betas (.5,.99)、weight decay 1e-4。有效 batch 96，micro 32×3；pixel micro 4。Generator/Discriminator clip 1.5/2.0。 |
| 调度与 EMA | warmup 150 更新，LR floor 为峰值 8%；checkpoint 发布 EMA β=.994。最终文件不含可恢复 optimizer/RNG 的完整 checkpoint 状态。 |
| 精度与编译 | BF16 autocast、fused AdamW、模型级 `torch.compile` 与 GPU 采样在 R6.1 重新配置矩阵中明确；这些加速开关不能反推 V35 Final 当次确切 runtime。不要把 `r6_zero_copy=true` 解释成整次执行已测零数据搬运。 |
| 常用调用 | 统一入口为 `python train.py --config <resolved JSON>`。V35 E配置 `configs/training/e_core_v35.json` 已通过本机 `--check` 预检，未执行训练。R6.1 18臂配置属于候选矩阵。预检不重建历史teacher池或恢复原始optimizer/RNG。 |

这些超参数与损失定义指向现役 V32 E 学生合同。Production E 保留 VGG 与 ConvNeXt/RGB Patch-SWD；R6.1 E 臂关闭 Patch-SWD 是独立候选消融设置，并没有替换生产配方。R6.1 E111 在相同 seed、2800 更新和 λ=.75 下提供 Moments/GSS/GAN 新损失消融，但并未完整复刻旧 teacher lineage，因此其 Best observed 项不覆盖 Production。

## P-Core Production 配方

| 字段 | 已核对设置 |
|---|---|
| 模型 | `PCoreSLFUNet(base_dim=208,u_dim=417,cond_dim=384,use_gamma=True,normalize_u=True)`，44,540,532 参数；C2 EMA checkpoint 标记 3,500 optimizer updates。 |
| 训练终点 | Noise-to-data latent Flow Matching。`z_t=(1−τ)ε+τz_1`，噪声 `ε` 到目标真实 latent；Pseudo-Huber δ=.05；亮度 Y16 辅助项系数 .10。 |
| 样本组成 | 每次有效 batch 128，109 个五派自配对 + 19 个 Pool C 目标。3500 更新是有放回抽样曝光，不能视作 448,000 张互异目标。Pool C 条件张量有合成源图的 Y16 与真实目标的 latent/Q32/风格统计，存在跨源数据对齐边界。 |
| Pool C | 15%约为19/128。P3 的 Q0/C2（Stiefel+15%）复用 seed 20261334，Q3（Stiefel+0% self-match）新训 seed 20261135。0%→15% 的目标 Top-1 在 s=1.25 为78.17%→80.83%（+2.67pp，图像 source-cluster 配对 CI [+0.50,+4.83]），s=1.50 为88.83%→91.83%（+3.00pp）。这是跨训练 seed 的观察差值；区间不涵盖训练随机性，不能视为严格的 Pool C 训练因果估计。 |
| SWD | Production C2 配方每隔一个 update 取高 τ、未 content-drop 的前最多 6 项，在冻结 S10 解码器 RGB 与冻结特征中计算 endpoint Patch-SWD；梯度幅值目标按主损失梯度范数约 25% 封顶，放大不超过 2×，再总梯度 clip 1.0。固定 batch 拼接次序造成取样次序偏倚，详见 `02_P_CORE.md`。 |
| 优化 | AdamW LR 3e-4、betas (.9,.99)、weight decay 1e-4；warmup 200 更新，cosine 到 2e-5；effective batch 128。原 C2 manifest 未记录当次物理 micro，代码默认值不能冒充历史运行观测。 |
| EMA 与状态 | 每次更新 `lerp_(online,.004)`，等效 β=.996。最终 EMA checkpoint 不含 online、optimizer、scheduler 和 RNG 状态，不能精确续跑原始优化轨迹。 |
| 精度与裁剪 | BF16 autocast，gradient norm 1.0。原 C2 运行记录 44.34 分钟和峰值分配显存 7.248 GiB；不得用后续不同调用/硬件复写。 |
| SWD-off | R6.0/R6.1 纯 latent 候选在部分内容/LPIPS指标上有利，Top-1 与不同强度有退步。属训练成本—质量候选，当前不能直接升级。 |
| 复现命令 | V35 P配置 `configs/training/p_core_v35.json` 已经本机 `--check` 返回READY，验证trainer和必需资产合同；未执行训练。`r6_1_zero_copy.json`是seed42、18臂loss/周期/EMA候选矩阵，两者与历史生产训练身份不同。 |

## Conditioning、Encoder 与 Decoder

- **A0 Encoder** 使用艺术域微调 SD-VAE，RGB01 转换至 [-1,1]，取 posterior mean，乘 0.18215 得到 `z_s: B×4×64×64` scaled latent。它与 Style transfer student 的训练缓存有各自 lineage。编码、latent 归一化或源图 preprocessing 变动须按系统合同重新验证。
- **Q32/K8 Conditioning** 以灰度 ConvNeXt-Tiny Stage-3 布局经训练集 PCA frame 和逐图 Stiefel 极分解，输出 `32×16×16`；K8 路由使用 417-D Oklab+Haar+RGB-ConvNeXt 风格条件。Q32 抑制测得中心化 channel Gram 信息，空间 probe 76.33%，不应称为完全去风格。
- **A3** 不增加可训练参数。它把 E latent 的亮度拆成低频与保留的高频，并按训练集目标派的低频亮度/色度统计校准。A3 训练作用和推理作用分开，P C2 checkpoint 的 `analytic_mode=A0` 并不表示生产推理不运行 A3。
- **S10B** 为 10,657,943 参数（包含 checkpoint PQC）的研究统一 decoder。相对原 49.49M decoder 减少 78.5%。固定 latent P9b 目标 Top-1 增益约 +7.33 至 +12.17pp，DINO-C 等指标有代价。约 3.43× 独立解码速度来自较早 P2 测量，并非 P9b 同批测速。缩放 latent 必须走 `decode_s10`。

## 正式、最佳观测与推荐路线

Production 的合同、损失与推理路径以冻结的 E/P 和 S10 权重及受过质量验收的3060路径为准。2026-12-04的本地哈希核查更新了若干历史资产缺失快照，V18 cache、V19 foundation、V22 teacher pool与Pool C目前存在。V20 core KNN bank仍缺，它限制条件缓存重建，但当前训练可直接读取已存在的Stiefel/K8/E-stats缓存。详见[训练复现](../reproduction/TRAINING.md)与[资产清单](../reproduction/ASSET_MANIFEST.md)。

R6.1 Matrix 使用 seed 42，18 臂，56,700 次更新，144 个 endpoint Test750 评测。该候选矩阵的 E 臂关闭 Patch-SWD；此设置与启用 VGG/CNX Patch-SWD 的 Production E 不同。E111→E110 去掉 GAN 后训练由18.85分降至15.05分，Q从6.40166降至6.26589，目标 Top-1 从43.33%降至30.83%。E001（GAN-only）Q略高于E111但Top-1更低。P2500较P111的s=1 Top-1 +6pp、Q −.045。此处结果表明权重 trade-off，不得挑单点冒充整体最佳模型。

P5000 在 s=1.00 的 Q=5.33844、Top-1=53.33%，均低于 P111 的5.50739、56.67%；LPIPS=.60383 则高于 P111 的.59182，属于更差结果。LPIPS 越低越好，不能把“分数更低”作为这组三指标共同的变化方向。

R6.1 P111 dense 轨迹只完成 25/35 checkpoints、50/76 个计划增量评测，step2200 中断，末段缺测。s=.85 的已测 Q 峰在2800步，s=1峰在3200步，Top-1峰在1900步。2800步是查看已测后缀后选出的 subtrajectory minimax oracle，不是部署停止器。CPU探针噪声起点、草稿和CFG配置不同，也无法取代同协议前瞻验证。

R6.3 明确是待执行计划，不能写作 online/EMA 重组实测。闭集 V35 为 production，R6.1 R6.3 为 candidate/planned。完整指标、运行来源与失败路线见[实验台账](EXPERIMENT_LEDGER.md)、[R6.1 逐项结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[早停计划](../archive/historical/experiments/r6_1/CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md)、[负结果](negative-results/NEGATIVE_RESULTS.md)。

## 统一验收建议

推荐下一轮把现有 R6.1 步数候选按 2800 / 3500 固定训练预算对照多 seed，使用独立源级 holdout 标定，完整报告 Cross600 的 DINO-C/DINO-S/CSD Top-1/LPIPS、Same150 控制、实际 batch/micro、EMA 与在线权重、Pure training time 与阶段 wall time。此为研究建议，不等于已确认生产 recipe，也不授权改模型或启动训练。
