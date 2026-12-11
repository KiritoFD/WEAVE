# P-Core K1 + 2B 实验资产审计

日期：2026-12-12。本文与 [assets.json](assets.json) 是 CPU-only 只读资产审计。它锁定 4090 本轮 P00/E00 权重、K1/A3、裁判与任务缓存，并核对 P11d 当前配置及初始化。没有启动、停止或干预 GPU 进程。

## 已核验的权重与配方

P00 使用远端快照 `runs/tuning_24h_seed42/P00_b64_frozen/p/P00_b64_frozen/derived/snapshot_ema_b996.pt`，大小 178,214,712 字节，SHA256 `cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16`。载荷记录 step 3500、posthoc EMA β=.996、seed 42、paired RNG、44,540,532 参数、K8、A0、batch 64 / micro 32、LR `3e-4`、Pool C=.15 和 SWD 开启。E00 使用 `runs/tuning_24h_seed42/E00_pixel4_frozen/e/ecore/E00_pixel4_frozen/derived/snapshot_ema_b994.pt`，44,596,946 字节，SHA256 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35`，记录 step 2800、posthoc EMA β=.994、seed 42、paired RNG、LR `4.5e-4`、micro 32 / pixel micro 4。两份权重的在线目录 manifest 合同也已读取。都未发现权重 `.done` 标记，身份依据是 checkpoint 内元数据、训练轨迹 manifest 与实测文件 SHA。

目录 `runs/bundle_P00/manifest.json` 是旧 manifest，仍列 P8/C2 与旧 E-Core 的大小及 SHA。审计没有用这个 manifest 反推 P00/E00 身份，也没有修它。`assets.json` 另记了各单独 payload 的当前字节身份，便于之后建立本轮只读合同。

K8 银行是 `runs/v32_nodino/cache/k8_cnx417_bank.pt`，5,552,862 字节，SHA256 `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a`。其形状是 5×8×417，字段为 Oklab(27)+Haar(6)+ConvNeXt Stage-3 RGB 均值(384)。当前最佳推理的 K1 定义为 `sub_raw417[tid].float().mean(1)`，即八个预拟合子原型的等权平均；它不等于从每类 180 个训练样本重新计算的均值，审计中测得二者最大逐维差为 .4961。A3 priors 为 3,208 字节，SHA256 `ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571`。P00 配方是 A0，训练桥接未启用 A3；P11 也必须保持 A0，避免把 bridge 改动混入 content-drop 因果项。

## P11d 当前运行核对

4090 上当前可见的正式候选为 `P11_dc65_k8_20261212d`。只读读取的 `P11d_check.json` 状态为 `READY`，表示预检通过。其 P recipe 与 P11 目标相符：3,500 步、LR `3e-4`、batch 64 / micro 32、`drop_content_prob=.65`、`style_instance_prob=.75`、`style_bank_mode="k8"`、paired RNG、SWD 开启、Pool C=.15、online-only 及每 100 步轨迹，`analytic=A0`、不加错草稿或 mod32。在线 manifest 合同 SHA 为 `c7946089fb8030ed288d8b9014e0053455729374b2c5bc31d983c17f68f11853`。

我用远端项目 Python 对 P00、P11d 和共享初始化文件做 CPU `mmap` 比较。共享初始文件 `runs/tuning_24h_seed42/init/P_seed42/P_step0.pt` 大小 178,203,380 字节、文件 SHA256 `3510d8771994934aa87613d60978494b0f9657b1089dfcd2f9a2018550ad3d0a`，其中内部 state SHA 为 `76b42a0c2cb27fa53bbe018153be557c76ad2d7c9e0124c9497142504b95678c`。P00 与 P11d 的 step-0 文件外层 SHA 不同，因为 checkpoint envelope 和 recipe 合同不同；但是提取其 118 个模型参数后，P00 step-0、P11d step-0 与共享初始化的每个张量完全相同，最大绝对差为 0。CPU 审计没有初始化 CUDA。

审计时 P11d 日志已到 step 800，在线轨迹 manifest 已登记至 step 1100。它仍是进行中的训练臂，不能标记为 3,500 步完成，也不能视为出现最终 EMA 或最终质量。计划优先级仍是先完成 P11，再视剩余时间决定 P13、P12，同时给训练后筛选和 All750 留足预算。

## 可以复用的 All750 评分合同

远端 4090 checkout 与当前本地快照的 `tasks_750.json` SHA 相同：`8b578c2bc421f954fba2d76c64ed763d1a91c01522c29181d88f1231b83bbb12`，协议是 750 条任务，即 Cross600 + Same150。两个实际被 `src/eval/measure.py` 读取的缓存在本地与远端字节 SHA 完全一致：

- `runs/v6_r2/cache/tasks750_source_features.pt`，482,857,209 字节，SHA256 `e5f14575030a7dc352d121afcb10613cdce82f49a1a93b4c48677aa022f634c6`。
- `eval_protocol/cache/references_v1_features.pt`，244,917 字节，SHA256 `2cbbd306b4b59ba5922a85b6336a83ab1d82baaab6e5274d4007e2751394e5bc`。缓存包含五类各 30×384 的 DINO CLS 特征，以及五个 512 维 CLIP 原型。

source cache 含 150 个 `raw_rgb`、`raw_dino`、`raw_csd` 条目。按部署预处理逐张重读当前 150 个 Test750 source JPEG 并与冻结 `raw_rgb` 比较，最大绝对差为 0。评分使用当前生成 PNG、冻结 source feature cache、冻结 reference feature cache、`tasks_750.json`、FeatureStack 裁判及 CSD 原型，不会在评分时重新读取 reference JPEG；因此可在绑定以上字节合同的前提下复用 All750 评分路径。

reference RGB 边界需要单独保留：`references_v1.json` 的 150 个 reference 文件中，当前工作区只有 29 个文件 SHA 与 manifest 匹配，121 个文件 SHA 漂移，五类分别有 7/30、6/30、8/30、5/30、3/30 匹配。冻结特征缓存没有逐 reference 的原始 RGB 或像素 SHA，故它能锁定现有指标计算所使用的特征，不能证明当前 JPEG 与生成缓存时的原 RGB 逐位相同。按固定缓存重算时仍可比较结果，但报告必须明确“使用冻结裁判特征合同”，不得写成“当前 reference RGB 已完全复现”或“新鲜原图重新编码”。

另行完整载入新的 FeatureStack 需要当前本地缺少的 CSD-ViT-L 2.438 GB checkpoint；4090 侧路径可见，但本轮未传输。DINO、CLIP、LPIPS 及 CSD 原型的远端文件身份和大小记在 JSON 中。冻结特征评分路径已经可用，不应为了这次审计在 GPU 上重建 reference 特征。

## 搜索与留出样本

当前独立 All750 曲线已有 P00 K1 + 2B No-Struct 的 Test750 结果，可用于初始化和方案比较。`s=.90` 的 All750 为 BSS `.659643`、DINO-C `.599559`、DINO-S `.578709`、Top-1 `78.67%`、LPIPS `.537997`；Cross600 Top-1 为 `74.33%`，Same150 Top-1 为 `96.0%`。这些已反复进入 Test750 开发分析，不能再称作本轮新搜索集或独立泛化集。现存曲线也没有本轮计划中的独立 150–200 source/spec 合同或新 λ×τ 数据。

4090 上存在 `runs/v35_final/calib/train_calib_300_spec.pt`，47,604,354 字节，SHA256 `7ecc832a3adf5b748673d07e6b08343e1a4a87b34fbf6d8dba7f6ddf2665afaa`。CPU 检查确认 60 个 source、60 个 reference，彼此无交集；五个画派各 12 个 source、共 300 个 source×目标画派任务，来源是 `train_4400` 核心训练图。可从其冻结 task/cache 中，在正式评分前预先抽出分层的 150 或 200 个任务用于内部参数筛选，分别覆盖 30 或 40 个 source paintings。它只有 60 个独特 source，不能说有 150–200 张独立源图，更不是与训练集或作者身份独立的 holdout。需要锁定 source position、task IDs、src/ref index 和清单 SHA，并将筛选和最终确认严格分开。

`runs/v34_frontier/holdout/holdout_750_spec.pt` 为 118,976,322 字节、SHA256 `176903a04cf128cae1a9cacb0d94130619dcee302c5819a62f98b90a2dea6527`。它是 150 张工作不重叠 source、150 张 ref 和 Cross600+Same150 协议。本地集合与 train_4400/Test750/references 的 canonical painting IDs 零重叠，但作者仍有交集，因此只称 work-disjoint holdout，不称 artist-OOD。当前 F1 的 150 作者、750 全 cross 历史 summary 仍在，但它的冻结 spec/raw 未出现在本地或 4090 当前 working tree；这轮 F1 artist holdout 还不能验收。

## 判读

现阶段资产闭合度足以复用 P00/E00 K1+2B 对照与固定 cache 的 All750 指标合同。意外但可确认的关键点有三项：P00 实际未训练 A3 bridge；K1 是八个拟合中心的等权均值而非训练样本直接均值；当前 150 张 reference RGB 中 121 张文件字节与清单漂移，但 scorer 使用的 DINO/CLIP reference feature cache 在两端完全同 SHA。独立 150–200 任务筛选可以从 60 张内部 calibration sources 派生，但这不增加独立源图数量，也不能代替 F1。

更完整的逐路径、文件字节、SHA、缓存输入合同、P11d 配置和 step-0 张量比较见 [assets.json](assets.json)。
