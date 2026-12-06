结合你提供的消融台账（abl.md）、技术报告（CLEAVE_TECHNICAL_REPORT_CN.md）以及代码库（src/model/ 与
src/train/），下面为你做一次主线对齐的全面盘点：先厘清哪些消融已经闭环、哪些存在归因缺口，然后按主线叙事锁定最该补的“部件开关消融”，最后给出针对
RTX 3060（时间预算充足） 的可执行排期方案。

一、 现状盘点：哪些已完成？哪些仍缺干净证据？

对照技术报告的四大主线（条件过滤 \rightarrow 双核草稿与 A3 锚点 \rightarrow P-Core 重绘与原型路由 \rightarrow
S10B 解码），现有消融的完成度可以分为三类：

> **执行更新（2026-12-07）**：新A1–A5的177臂全量队列已在3060的tmux启动，GPU smoke 13臂×8任务通过，运行路径和暂定ETA见 [`progress.md`](progress.md)。**执行更新（2026-12-06）**：已验收的历史 3060 25 臂冻结权重消融及余项见 [`progress.md`](progress.md)；当前证据优先级和计划假设纠正见 [`conclusions.md`](conclusions.md)。25/25 历史结果已按 task-id 顺序和 750=600+150 结构核对；其中 11 臂原 PNG/meta 已清理，仍可复用逐任务评分文件，但无法再追溯生成像素哈希。该历史矩阵不等于本计划 A1–A5 完成或训练因果实验。

| 类别                                         | 已覆盖的模型设计 / 部件                                                                                                                                                                                                                                                                                                  | 当前证据状态与审稿人可能挑刺的漏洞                                                                                                                                                                                                                 |
| :----------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. 已彻底闭环**<br>（因果链完整）                    | • **P 起点切换**（原图 vs 原图+A3 vs E 草稿 vs E+A3）<br>• **等内容锚定对照**（固定 `DINO-C=.50/.61/.70`）+ **交叉错目标控制**<br>• **Stiefel $Q_{32}$ vs 白化/PCA/Raw**（Gram 探针 + 双训练 seed 对照）<br>• **双核 E+P vs 单流 `Unified58M`**（等内容点 +20.84 pp）<br>• **P-Core 容量**（22.29M vs 44.54M 跨起点×强度交互）<br>• **步数与压缩负结果**（4/5/6 步积分、`enc20` 剪枝、单分支蒸馏） | 证据非常扎实。<br>⚠️ **唯一文档瑕疵**：`abl.md` 指出正文 P1（10.17/17.17/66.17/69.00）与 V35 25 臂（11.83/40.67/65.83/68.50）属于两套权重/管线口径，论文主表与附录必须统一到 V35 最终冻结权重口径。                                                                                       |
| **2. 仅做过“冻结权重推理干预”**<br>（缺机制拆解或从头训练对照）     | • **P-Core 结构输入**（推理时置零 $Q_{32}$、置零 $Y_{16}$）<br>• **$K=8$ 子学派原型**（对比 $K=1$ 类均值、无原型仅类别 ID）<br>• **四分支 Dual-CFG**（4B vs 3B vs 2B vs 1B vs $\phi$\-rescale）<br>• **E-Core 输入条件**（推理时置零 $Q_{32}$、置零 $C_{64}$）<br>• **A3 校准模块**（仅测试了整个 A3 的开/关）                                                                    | 1\. **推理置零 $\neq$ 组件无效**：推理时直接置零 $Q_{32}$ 或改 $K=1$ 会导致 Top-1 虚高、`DINO-C` 暴跌；除了报告固定旋钮，**需要补齐等内容锚定（Equal-Content）口径**，并对关键结构做从头训练验证。<br>2\. **复合模块未拆解**：如 A3 内部（低频亮度 vs 色度 vs 高频保持）、$K=8$（场景匹配路由 vs 随机路由、417D 三分量）、E-Core 内部门控均未拆开。 |
| **3. 存在混杂因素或尚未消融**<br>（`abl.md` 与代码中暴露的空白） | • **E-Core 的 `Patch-SWD` 与 P-Core 的 `S10-SWD`**<br>• **P-Core 的 `Pool C`（15% 真实数据混入）**<br>• **S10B 解码器的内部机制**（Taylor 剪枝 vs Haar-HH 谱损失）<br>• **E-Core 的双判别器（VGG+ConvNeXt）与 `LCN` 损失**<br>• **Zero-DINO（ConvNeXt-Stage3）替代 DINOv2 条件主干**                                                                        | 1\. `abl.md` 明确写明：**SWD 目前无干净数字**（R6.1 全关了 SWD），**Pool C 跨了训练 seed**，**S10B 仅证明了整块替换有效**。<br>2\. 代码中有现成开关（如 `disable_lcn`、`include_vgg/cnx_discriminator`）但尚未跑同初始化对照。                                                             |

二、 结合主线：哪些关键部件需要补充“开关消融”？

结合你的主线故事与 src/model/、src/train/config.py 中的实际实现，以下 10 个关键部件开关 是最值得补充的重点：

主线模块 1：E-Core 草稿器与 A3 解析校准（系统第一大贡献源）

1.  A3 解析校准的内部三开关拆解（纯推理，极高性价比）
      - 为什么重要：正文第 3.2 节强调 “A3 保留草稿的高频亮度，将低频亮度和色度分别对齐到目标画派的离线统计”。目前只有 A3 整体开/关。
      - 开关设计：在原图起点和 E 草稿起点上，分别测试 4 种状态：
          - A3-Off（无校准）
          - A3-Chroma-Only（仅对齐潜空间色度 P_C(z)，不动亮度）
          - A3-LumaLF-Only（仅对齐 Haar-LL 低频亮度，不动色度）
          - A3-Full-NoHFKeep（连高频亮度也一起做全局均值/方差对齐，不保留 Haar 高频） vs
            A3-Full（正式版：低频亮度+色度对齐，保留高频亮度）。
      - 预期主线支撑：直接证明“色度对齐提供主分类增益，低频亮度对齐提供色调增益，而保留高频亮度防止了 DINO-C/LPIPS 退化”。
2.  E-Core (UnifiedHybridUNet) 的三个核心架构开关（推理干预 + 从头训练）
      - 看 src/model/e_core.py 的代码实现，E-Core 有三个非常有特色的设计目前完全没有单独消融：
          - 开关 A：高频源图释放门控 gate_src = (1.0 - 0.80 * amount)。代码注释写明 “releases 80%
            edge lock at lambda=1 while keeping lambda=0 exact”。25 臂里只测了去掉
            C_{64}（此时 luma * gate_src 还在）。需要对比：gate_src = 1.0（不释放源图高频锁死） vs
            gate_src = 1 - 0.8\lambda（正式版） vs gate_src = 0（完全断开 luma 和 c64）。
          - 开关 B：解码器空间路由 SpatialRoutedResBlock（dec32 & dec64 的 route +
            route_gate）。目前推理去掉 Q_{32} 是把 16×16 瓶颈的 SPADE 和 32/64 解码器的 Spatial
            AdaGN 一起关了。应当拆开：仅保留 16×16 瓶颈 Q_{32}、关闭 r32/r64 空间路由（将 smod1/smod2
            输出置零，或从头训练一臂无 SpatialRoutedResBlock 的 E-Core）。
          - 开关 C：E-Core 内部前向色度预热 z_0 = z_s + 0.35\lambda(\text{aligned}-z_s)
            与噪声通道 0.12\lambda\epsilon。测试去掉 0.35\lambda 内部预热、去掉
            0.12\lambda\epsilon 噪声通道对草稿和下游 P-Core 的影响。
          - 开关 D：E-Core 拓扑对比（flat 6.7M UnifiedEditor vs unet 11.13M
            UnifiedHybridUNet）。代码 src/model/student.py 中已有 arch="flat" 和
            arch="unet"，同配方跑一臂 flat 可直接证明多尺度 U-Net 瓶颈优于平铺膨胀卷积。

主线模块 2：条件过滤（Zero-DINO + Stiefel Q_{32}）与 K=8 原型路由

3.  K=8 路由机制的“真假路由”拆解与 417D 特征三分量开关（纯推理 + 小规模扫描）
      - 为什么重要：25 臂消融中，s=1.50 下 K=1（类均值）的 Top-1（96.17%）比 K=8（90.50%）还高，虽然 DINO-C
        掉了 0.0228。审稿人很容易问：“既然 K=1 分类率更高，为什么非要用 K=8？你的 4×4 灰度场景匹配
        (match_cnx_k8_submode) 到底有没有起作用？”
      - 开关设计：
          - 路由方式开关：保持同一个 K=8 原型库不变，对比 ① 场景构图匹配路由（match_cnx_k8_submode，正式版）、②
            随机子学派路由（Random k \in \{1..8\}）、③ 最差/反向匹配路由（\arg\min cosine
            similarity）、④ K=1 类均值，并画出完整强度曲线（s \in [0.60, 1.50]）在相同 DINO-C 锚点下的
            DINO-S / Top-1 / LPIPS。这能一锤定音证明：场景匹配路由是为了匹配源图构图，从而在相同风格强度下保住 DINO-C！
          - K 值扫描：测试 K \in \{1, 2, 4, 8, 16\}。
          - 417D 原型向量三分量开关：u_style（417D）由 Oklab 颜色矩（27D）+ Haar 小波能量（6D）+
            RGB-ConvNeXt 均值（384D）
            拼接而成。分别掩码置零这三块（Only-384D、No-Oklab27D、No-Haar6D），展示三类统计量在色彩、笔触纹理和语义风格上的互补性。
4.  Zero-DINO 条件主干开关（ConvNeXt-Tiny Stage-3 vs. DINOv2-S/14）
      - 为什么重要：代码 conditioning.py 的核心卖点之一是用 12.35M 的冻结
        ConvNeXtTinyStage3Extractor 彻底替换了 22M 的 DINOv2（既提速省显存，又彻底消除了“生成条件与评测裁判同为
        DINOv2”的同源偏置质疑）。
      - 对照设计：给出一组明确的 DINOv2 条件版 vs ConvNeXt-Stage3（Zero-DINO）条件版
        的参数量、提取耗时（ms/img）与 Cross600 质量对照表。

      - **公平性边界**：当前 P checkpoint 固定接收 32-channel Q32，不能改变 projection rank 后直接评它并声称 rank 因果。先对 r=8/16/32/64 做严格 Stiefel Gram 和空间相关 probe，再决定是否训练对应下游模型。DINOv2 替换 ConvNeXt 同样要求相应 E/P 配套训练，固定权重更换 extractor 会同时变换条件形状与分布。已有 V33 Q64+ 结果中 Gram probe 两臂均为 `.2067`，空间相关由 `.7912` 降至 `.7278`，Q64+ 不能当作单调 rank 扩容。
5.  P-Core “仅 16×16 瓶颈注入结构”与结构输入的从头训练消融
      - 为什么重要：25 臂中去掉 P-Core 的 Q_{32} 或 Y_{16} 只是推理期置零（OOD 干预）。此外，PCoreSLFUNet
        主张 “Pure generative 64x64 / 32x32 stages (zero source edge skips), 16x16
        bottleneck receives ONLY Q32 + y16_lcn”。
      - 从头训练开关：
          - P_train_no_Q32（从头训练仅用 Y_{16} 的 P-Core）
          - P_train_no_Y16_in（从头训练仅用 Q_{32} 输入的 P-Core，区别于仅关掉输出端 Y_{16} loss 的
            P_y16_off）
          - P_train_with_32_skip（或启用 conditioning.py 中的 SemanticControlAdapter
            在 32×32 注入源图结构），验证为什么强重绘主线要把源图结构严格限制在 16×16 瓶颈而不放开高频跳跃连接。

主线模块 3：训练目标与数据配方的“干净因果闭环”（填补 abl.md 明确漏洞）

6.  E-Core 与 P-Core 的 SWD（Sliced Wasserstein Distance）同种子干净开关
      - abl.md 第 4 节指出：“SWD 的单独贡献目前没有干净数字：R6.1 的 E Patch-SWD 和 P S10 SWD 都关闭”。
      - src/train/config.py 中已有现成布尔开关：
          - E-Core：固定 shared_init_dir（E_step0.pt, seed 42, 2800
            步），在完整配方（Moments+GSS+GAN 全开）基础上跑 disable_patch_swd: false（正式版） vs
            disable_patch_swd: true（R6.1 的 E111）。同时补一臂 disable_patch_swd: false
            + include_gan_discriminator: false，检验开启 Patch-SWD 后 GAN 的边际贡献（消除
            R6.1 的交互疑虑）。
          - P-Core：固定 shared_init_dir（P_step0.pt, seed 42, 3500 步），对比
            disable_s10_swd: false（正式开启高 t 像素空间 SWD） vs disable_s10_swd:
            true，并可顺带对比 swd_policy: "first6" vs "uniform6"。
7.  P-Core Pool C（15% 真实艺术图像锚点池）的同种子干净开关
      - abl.md 第 3 节指出：“Pool C 的 0%/15% 对照在强重绘端有正向读数……但训练种子不匹配，不能当作干净的单因素因果估计。”
      - 直接用同一个 P_step0.pt 和 seed 42，跑 0% Pool C vs 15% Pool C（3500
        步），彻底把这个因果漏洞补上。
8.  E-Core 双判别器拆解（VGG-D vs ConvNeXt-D）与 LCN 损失开关
      - src/train/config.py 的 ECoreConfig 中有三个现成开关在 R6.1 中没被单独拨动：
          - include_vgg_discriminator: bool 与 include_cnx_discriminator:
            bool：分别跑 仅 VGG 判别器、仅 ConvNeXt
            判别器、双判别器全开，证明双主干判别器在纹理与构图判别上的互补性。
          - disable_lcn: bool：对比开启 vs 关闭 LCN 局部对比度结构损失对 E-Core DINO-C 和 LPIPS
            的作用。

主线模块 4：S10B 解码器的机制归因拆解

9.  S10 decoder 的“重要性校准 vs 结构剪枝 vs 域内恢复”机制拆解
      - 已核对 [`03_SYSTEM_AND_REPRODUCTION.md`](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)：生产 S10B 是 A0 decoder 的 Taylor channel pruning，随后真实 RGB `L1 + 0.5·LPIPS(AlexNet,512px)` 恢复。三级 RGB Haar-HF 项只参与 Taylor 重要性校准目标（Charbonnier + 0.5·Haar-HF）；正式微调没有 Haar-HH、GAN 或 CSD loss。不能把生产 S10B 标作“Haar-HH 微调臂”。
      - 本机有官方完整 SD0 safetensors，可作 **SD0** 49.49M decoder+PQC baseline，但它不是配套生产 A0 decoder。原 A0 full decoder、中间微调/剪枝 checkpoint、剪枝 calibration 产物和 78,661 行 decoder latent/RGB train cache 目前均未在本机找到。
      - 因果矩阵须使用同一 A0 decoder 与 PQC 初始化、同一校准样本、相同目标 forward width、同一训练数据/预算，比较：①A0 原宽度零步；②Taylor-pruned 零步；③Taylor-pruned + L1/LPIPS；④Taylor-pruned + 新增 RGB Haar recovery loss。另将剪枝 calibration 的 `Charbonnier` 与 `Charbonnier + Haar-HF` 作为独立因子；新增 recovery HF 臂不能冒称 S10B 正式损失。
      - 固定同一 latent 的 SD0 vs S10B 现有读数仍作为跨 checkpoint decoder 的历史参考，不填充 A0 同起点机制矩阵。success updates、seed、PQC 状态、micro/accum 和 checkpoint 选择须一致；final metadata 的名义 updates 不能替代实际更新数。

主线模块 5：统计严谨性加固

10. 核心训练消融的多训练种子（Multi-Seed）复验
      - abl.md 开篇声明：“bootstrap 区间覆盖 150 个源图簇的抽样不确定性，不包含训练种子方差”。
      - 注意代码 src/train/config.py 第 273 行与 src/train/train.py 第 97、126 行写死了 if
        self.scratch and self.seed != 42: raise
        ValueError(...)。因为你的时间预算充足，只需把这处校验改为允许
        seed in {42, 43, 44}（并为每个 seed 生成对应的 shared_init_dir_seed43 /
        seed44），对最核心的 3～4 个训练开关补跑 2 个额外 seed，论文就能报告 3-seed 均值 \pm
        标准差，审稿说服力会提升一个档次。

三、 RTX 3060 消融实验执行计划（按阶段与耗时排期）

在单张 RTX 3060 (12GB) 上，利用代码库已有的 bf16 + channels_last + fused_adamw + r6_zero_copy
零拷贝缓存管线：

  - 单次 Test750 推理评测：E-only / 解码器替换约 1.5 分钟/档；P-Core（6 步 4 分支）约 3.5～4.5 分钟/档。
  - 单次 E-Core 从头训练（2,800 步，batch=96, micro=32, pixel_micro=4）：约 1.5～2.2 小时。
  - 单次 P-Core 从头训练（3,500 步，batch=128/256, micro=64/128）：无 S10-SWD 约 2.0～2.8 小时，开
    S10-SWD 约 3.2～4.0 小时。

既然时间预算充足，建议按 “先零训练成本拿满推理拆解 \rightarrow 再补齐 abl.md 四个训练因果漏洞 \rightarrow
再做架构级重训与解码器拆解 \rightarrow 最后补多 seed 方差” 的顺序推进：

阶段一：零训练成本的部件开关与等内容复算（原预计 ~4–6 小时；A2 prototype-K scan 与 A5 四格为新增，需实测重算）

特点：完全复用现有冻结权重和缓存潜变量，只需写轻量推理评测脚本或加推理布尔开关，一天之内即可出齐全部 JSON 和配对 Bootstrap CI。

| 编号     | 实验名称                                  | 具体操作 / 开关设置                                                                                                                                                                                                                                      | 评测档位与输出指标                                                                           | 预计 3060 耗时 |
| :----- | :------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------- | :--------- |
| **A1** | **A3 解析校准内部四开关拆解** | Source/E-Draft 起点各测试 A0、A1、A2、A3、full-luma；P s=.85/1.00/1.50，E-only λ=.90 的 A0/A3 分列 | Cross600 四指标，Same150另列，150-source paired CI | 3060 smoke 后计时 |
| **A2** | **Prototype 数量、K8 路由与 417D 分量拆解** | 固定train-side 180 core/画派与归一化417D特征，重聚类 `K∈{1,2,4,8,16}`；K8 production bank比较matched/random/anti/K1 mean；mask Oklab27/Haar6/CNX384 | P `s∈{.60,.85,1,1.25,1.50}`，报告 DINO-C 锚点曲线、source-paired CI | 3060 smoke 后计时 |
| **A3** | **E-Core 内部门控与空间路由推理开关**              | 在 `src/model/e_core.py` 中通过开关测试：<br>① `gate_src=1.0`（不衰减源高频） vs `1-0.8\lambda`（正式） vs `0.0`<br>② 关闭 `dec32/dec64` 的 `SpatialRoutedResBlock` 调制（`r32=0, r64=0`）但保留 16×16 瓶颈 $Q_{32}$<br>③ 关闭内部 $0.35\lambda$ 色度偏移 / 关闭 $0.12\lambda\epsilon$ 噪声通道 | E-only $\lambda \in \{0.50, 0.75, 0.90, 1.00\}$ + 下游 P-Core $s=1.00$                | \~1.0 小时   |
| **A4** | **核心 P 部件的等内容锚定复算** | 对 Q32-off、Y16-off、K1 mean、1B/2B/3B CFG、no-phi 五级强度曲线，插值到 DINO-C=.50/.55/.61；只在曲线单调且锚点被观测覆盖时报告 | Top-1/DINO-S/LPIPS 源图 paired CI；未覆盖不外推 | 3060 smoke 后计时 |
| **A5** | **正确条件/正确草稿交叉错目标控制** | 固定全链参数与共同 epsilon，正确/错目标 P 条件 × 正确/错目标 E+A3 草稿完整 2×2，`s=.85/1.00/1.50` | 分离 P 条件、目标导向起点及交互，并与 V35 错目标控制同权重对齐 | 3060 核验后计时 |

> **当前执行边界（2026-12-06）**：用户要求执行这份计划在 3060 上的消融。本轮只准备并推进 A1–A5 冻结权重推理矩阵；B1–B4、C1–C4 与多种子仍保留在下方研究计划，尚未改训练器或启动训练。尤其不改 R6 zero-copy 路径。若后续要进入同初始化训练臂，须单独核对配置与 step0 合同，再按 GPU 空闲状态串行执行。

阶段二：训练配方与损失函数的干净因果闭环（预计总耗时：~22–28 小时）

特点：无需修改模型结构代码，100% 复用 src/train/config.py 已有 JSON 字段，全部共享同一个
shared_init_dir（seed=42 的 E_step0.pt 与 P_step0.pt），逐一填平 abl.md 中指出的未隔离项。

| 编号     | 实验名称                                | JSON 配置开关（相对于正式基线单因素改变）                                                                                                                                                                                                      | 解决的主线问题                                                    | 预计 3060 耗时        |
| :----- | :---------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------- | :---------------- |
| **B1** | **E-Core `Patch-SWD` 干净开关与 GAN 交互** | 共享 `E_step0.pt`（2800 步）：<br>• `E_full_swd_on`：`disable_patch_swd: false`（全开正式配方）<br>• `E_full_swd_off`：`disable_patch_swd: true`（对比 E111）<br>• `E_noGAN_swd_on`：`disable_patch_swd: false, include_gan_discriminator: false` | 给出 E-Core `Patch-SWD` 的干净单因素净贡献，并验证在开启 SWD 时 GAN 依然不可或缺    | \~5.5 小时<br>（3 臂） |
| **B2** | **E-Core 双判别器拆解与 `LCN` 损失开关**       | 共享 `E_step0.pt`（2800 步）：<br>• `E_vggD_only`：`include_cnx_discriminator: false`<br>• `E_cnxD_only`：`include_vgg_discriminator: false`<br>• `E_lcn_off`：`disable_lcn: true`                                                    | 证明为什么 E-Core 需要 VGG+ConvNeXt 双判别器，以及 LCN 损失对结构保真的贡献        | \~5.5 小时<br>（3 臂） |
| **B3** | **P-Core `S10-SWD` 干净开关与采样策略**      | 共享 `P_step0.pt`（3500 步）：<br>• `P_swd_off`：`disable_s10_swd: true`<br>• `P_swd_first6`：`disable_s10_swd: false, swd_policy: "first6"`（正式版）<br>• `P_swd_uniform6`：`disable_s10_swd: false, swd_policy: "uniform6"`             | 彻底解决 `abl.md` 中“正式 P 配方的 SWD-on/off 存在跨 seed/版本差异”的遗憾      | \~9.5 小时<br>（3 臂） |
| **B4** | **P-Core `Pool C`（0% vs 15%）同种子对照** | 共享 `P_step0.pt`（3500 步）：<br>• `P_poolC_15`：默认 15% Pool C<br>• `P_poolC_00`：将 Pool C 采样比例设为 0%（纯合成池）                                                                                                                          | 消除 `abl.md` 指出的“Pool C 0%/15% 训练种子不匹配”问题，确立强重绘端真实锚点数据的因果增益 | \~5.0 小时<br>（2 臂） |

阶段三：主线核心架构部件的重训消融与 S10B 归因（预计总耗时：~25–32 小时）

特点：针对审稿人最关心的架构设计（为什么S10B有效？为什么E要用SpatialRouted
U-Net？为什么P只在16×16注入结构？为什么用ConvNeXt替代DINOv2？），提供从头训练的硬核证据。

| 编号     | 实验名称                          | 消融设计与实现路径                                                                                                                                                                                                                                       | 解决的主线问题                                                                        | 预计 3060 耗时                       |
| :----- | :---------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------- | :------------------------------- |
| **C1** | **Taylor 校准 / 剪枝 / 域内恢复消融** | 同一个生产 A0 decoder+PQC、输入 latent、训练池/seed/optimizer/更新预算；对比 A0 未剪枝零步、Taylor-pruned 零步、pruned L1/LPIPS、pruned L1/LPIPS+RGB-Haar 新损失；另做 Taylor calibration `Charbonnier` vs `Charbonnier+Haar-HF` 因子 | 分开评估重要性校准、结构剪枝和恢复损失；不把新 HF 臂冒称生产 S10B | A0与训练资产就绪后估时 |
| **C2** | **E-Core 架构与空间路由从头训练对照** | 固定 2800 步同训练合同：① flat 6.7M `UnifiedEditor`；② 相同 E-Core topology、关闭解码器空间调制但保留 Q32 瓶颈和共享 step0 结构；③ locked source gate=1.0 | 分离 U-Net 拓扑、Q32空间路由、源高频门控的训练贡献 | 约6小时，按 3060 measured throughput 重算 |
| **C3** | **P-Core 16×16 瓶颈结构约束从头训练对照** | 固定 3500 步同训练合同：① 只输入 Y16；② 只输入 Q32；③ Q32+Y16 且额外启用并实际进入 P forward 的 32×32 source structure adapter。各臂同 step0、数据、随机流和loss | 量化结构输入的独立贡献与更高分辨率 source 注入代价 | 约8.5小时，按3060实测重算 |
| **C4** | **Stiefel rank probe 与 extractor 配套训练** | ① 先对 r∈{8,16,32,64} 严格 Stiefel frame 测 Gram leakage / spatial-layout correlation；② 固定预测器接不同r须重训匹配的 E/P；③ DINOv2-small vs ConvNeXt Stage3 须训练匹配generator后比较，并报告judge同源限制 | 测试 r=32 是否是泄漏-布局拐点，Zero-DINO 是否能支持质量/耗时取舍；不对未训练的固定checkpoint直接换条件 | probe先跑；训练按3060实测预算 |

阶段四：核心结论的多训练种子（3 Seeds）加固与台账统一（预计总耗时：~20–25 小时）

特点：消除单训练种子偶然性，让全文核心表格无懈可击。

1.  解锁代码中的单种子限制：
      - 在 src/train/config.py（第 273 行 if self.scratch and self.seed != 42:）与
        src/train/train.py（第 97、126 行）中，将 self.seed != 42 放宽为 self.seed not in
        {42, 43, 44}，并按 f"runs/init_seed{request.seed}" 分别保存各 seed 的共享 step0.pt。
2.  精选 4 组主线对照补跑 seed=43, 44：
      - E-Core：E_full (SWD+GAN+Moments+GSS) vs E_no_SWD vs E_no_GAN（再跑 2 个 seed
        \times 3 臂 = 6 臂，约 11 小时）。
      - P-Core：P_full (SWD+PoolC15) vs P_no_SWD vs P_poolC00（再跑 2 个 seed
        \times 3 臂 = 6 臂，约 14 小时）。
3.  统一正文与附录的起点消融口径：
      - 将正文 P1 的旧口径（10.17% / 17.17% / 66.17% / 69.00%）与 V35 最终冻结权重 25 臂口径（11.83%
        / 40.67% / 65.83% / 68.50%）在文中明确区分标注，或者直接在 V35
        最终冻结权重上重跑一次带“错目标交叉控制（Wrong-P vs Wrong-Draft）”的完整表，使整篇论文所有数字 100%
        出自同一套最终权重（V35）。

四、 总结：优先级排序建议

如果按对论文主线支撑力 / 审稿人防御价值排序，最优先立项的前 5 件事是：

1.  【最快出结果】阶段一 A1 + A2 + A4：量化起点与解析校准交互、prototype K 曲线、路由/特征分量和结构输入的等内容前沿，判断 K1/no-Q32 分类增益对应的内容与 LPIPS 代价。
2.  【补齐明确漏洞】阶段二 B1 + B3 + B4：用 config.py 现成开关跑完同初始化的 E-Core Patch-SWD 开关、P-Core
    S10-SWD 开关 和 P-Core Pool C 同种子开关，彻底消除 abl.md 中列出的“无干净数字/种子不匹配”隐患。
3.  【机制归因闭环】阶段三 C1：按已核实的生产配置拆分 Taylor 校准、通道剪枝与 L1/LPIPS 恢复；Haar-HF recovery 是新候选，不是生产 S10B 训练损失。
4.  【架构不可替代性】阶段一 A3 + 阶段三 C2/C3：证明 E-Core 的 源高频释放门控 1-0.8\lambda + 解码器
    SpatialRoutedResBlock 以及 P-Core 的 仅 16×16 瓶颈注入结构。
5.  【统计硬度】阶段四：解锁 seed=43, 44，为核心训练消融加上跨训练种子的均值与方差，并统一 V35 最终权重口径。
