# 02 · P-Core 历史专篇：C2 训练及 P8 评测记录

> **状态：历史记录，不是现行 HELIOS 训练配方。** 当前采纳 P-Core 为 `P11_dc65_k8`，3500 updates、EMA β=.996，`drop_content=0.65`，SHA-256 `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0`。本章的 C2 权重审计、训练请求和 P8 推理结果只用于历史证据，不应套用于 P11。当前运行配置、K1+2B 调度与恢复状态见[最终配方](../../training/V35_PRODUCTION.md)及[采纳权重记录](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)。

**历史核查对象：**闭集 P-Core 的前代主权重 `C2_44m_q32_final.pt`；**代码与原始记录已核查至 2026-11-29**。本章区分 C2 实际训练、后来隔离消融和推理期 A3/调度，避免把该历史权重没有使用的监督嫁接到它身上。现行 P11 配方见本页顶部链接。

相关章节：[E-Core 配方](01_E_CORE.md) · [系统、复现与资产](03_SYSTEM_AND_REPRODUCTION.md) · [历史证据和最终调参建议](04_EVIDENCE_AND_TUNING.md)。报告入口见 [performance-final README](README.md)。

## 1. 历史 C2 权重审计与复现来源

| 项目 | 历史 C2 记录 |
|---|---|
| checkpoint | `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` |
| 权重 | EMA，训练更新 3500；checkpoint `step=3500` 表示 optimizer updates |
| 参数 | **44,540,532**，`PCoreSLFUNet(base_dim=208,u_dim=417,cond_dim=384,use_gamma=True,normalize_u=True)` |
| 配方标记 | `style_mode=k8`, `analytic_mode=A0`, `use_adapter=False`, `content_mode` 为 Stiefel Q32 |
| 原始运行记录 | `train_min=44.34 min`, `peak_vram_gb=7.248`（C2 `arm_report.json` 原始字段） |
| 论文侧典型推理配置 | 6 名义积分步；完整 P8 调度数值见 [03 系统章](03_SYSTEM_AND_REPRODUCTION.md) |

历史训练与加载入口：[`stage_c_capacity.py`](../../../exp/v34_frontier/stage_c_capacity.py)、[`train_common.py`](../../../exp/v34_frontier/train_common.py)、[`pcore_model.py`](../../../exp/v29_biglittle/pcore_model.py)、[`models.py`](../../../exp/v33_semantic_control/models.py)、[`common.py`](../../../exp/v35_final/common.py)。阶段原始汇总为 [`stage_c_report.json`](../../archive/README.md)；C2 的 `arm_report.json` 曾位于其 run 目录，历史归档中的 C2 规格亦保存在 [`V34_FRONTIER_REPORT.md`](../../archive/README.md)。

### 1.1 参数核对：旧的 22M 主干与当前 44M

主干是64→32→16→32→64的coarse-16 U-Net。**C2从随机初始化开始**，没有载入旧22M或E权重；若同名resume存在才恢复在线训练。输入潜变量`z_tau`为`(B,4,64,64)`；P-Core不接收E的64×64源结构或32×32空间特征直连。编码端enc64两个残差块（宽208），stride2的3×3卷积下采样到416通道的32×32并用两个残差块，再下采样到624通道的16×16瓶颈；瓶颈含SPADE结构调制、8-head self-attention和第二个SPADE块。解码端通过nearest式repeat_interleave上采样两倍、3×3卷积、与同层生成特征concat后1×1融合，然后两组PureStyle块，64×64结尾为GroupNorm(16)→SiLU→3×3 Conv4。内部skip64/skip32汇入本次噪声/流状态生成的特征，不能与源图结构skip混淆。

| 组件 | 张量 / 配置 | 功能 |
|---|---|---|
| 主干宽度 | `w0=208, w1=416, w2=624` | 基础宽度决定 44.54M 参数容量 |
| 目标风格标签 | 5-way one-hot | 闭集目标画派类别条件 |
| 全局风格向量 `u_style` | 417-D | 27-D Oklab 色彩统计 + 6-D Haar 描述 + 384-D RGB ConvNeXt Stage-3 通道均值；以全训练集统计标准化 |
| 内容条件 `q32_16` | `(B,32,16,16)` | Stiefel 极分解商后的粗布局条件，仅注入 16×16 瓶颈 |
| 亮度条件 `y16_lcn` | `(B,1,16,16)` | 源图低频布局/亮度局部对比归一化；也是唯一另一个瓶颈空间条件 |
| 时间 `tau` | sinusoidal 64-D，sin/cos，频率编码乘 1000 | 噪声到数据 Flow 时间 |
| gamma | 标量经 16-D sinusoidal embedding | 控制 Q32 从高保真细布局至 4×4 粗骨架的注入强度；历史早期配置关闭，C2/V35 主干启用 |
| 全局 `cond_mlp` | input `64+5+417+2+16=504`；两层 Linear，384 hidden | `Linear(504,384)→SiLU→Linear(384,384)→SiLU`，包括 dropout flags |
| 输出 | `(B,4,64,64)` | 速度场；末层卷积权重和 bias 零初始化 |

网络细节由 [`PCoreSLFUNet`](../../../exp/v29_biglittle/pcore_model.py) 定义；每个PureStyle残差块含两次`GroupNorm(16)→FiLM(cond)→SiLU→3×3 Conv`并加残差。Q32经`Conv2d(32,160,1)→GroupNorm(16)→SiLU→Conv2d(160,80,1)`形成80通道布局图，与1通道y16合为81通道，仅送入16×16的两组SPADE块；SPADE由`GroupNorm→3×3 Conv(struct,64)→SiLU→3×3 Conv(64,2w)`空间调制、3×3主干卷积、第二次归一化/AdaFiLM/3×3卷积构成。瓶颈为LayerNorm + 8头多头自注意力。残差FiLM块、SPADE和瓶颈注意力位于[`slf_flow.py`](../../../exp/v20/slf_flow.py)与[`ccf_model.py`](../../../exp/v18/ccf_model.py)。`dino_proj`是沿用的成员变量名称，其输入是当前ConvNeXt-derived Q32，并非DINO patch。主网络没有被当前交付改成Q64+、32×32 SemanticControlAdapter或test-reference Value支路。

## 2. C2 历史训练数据与精确采样

### 2.1 可核实的训练集

基础自配对池是 `runs/v18/cache/ccf_pool_cache.pt` 内经历史清理的 `train_4400` SD1.5/S10 缩放 latent `z` 及 `sid` 标签、`y_64`、`c_64` 等缓存。核心子集来自 `runs/v20/cache/core_knn_bank.pt` 的 `core_idx_per_style`，每派 180 张高密度样本：上游以每图 DINO 384-D moment cosine 的 KNN-30 均值、learned fiber classifier purity 和 blank-filter 组成评分后取 top-180。每 5 个更新中的 4 个更新使用 core，更新序号可被 5 整除时使用该派全部训练图。以 44M C2 的 batch=128 计算，代码将自配对的每目标派样本数设为 `[28,18,18,18,27]`（ER / Impressionism / Minimalism / Rococo / Ukiyo-e），不是简单五等分。C2 此时 core 训练图占主导；池内每一步有重复抽取，不是 epoch 遍历。

**Zero-DINO 精确定义与数据血缘：**最终 P-Core 的前向没有 DINOv2 输入、DINO 训练损失或 DINO 裁判；当前内容特征是 ImageNet 预训练 ConvNeXt-Tiny Stage-3 grayscale 256px 特征及其 train-only 投影。不能因此声称所有上游资产都从未使用 DINO：当前 `build_or_load_cnx_assets` 的 `core_idx_per_style` 是从历史 V20 `core_knn_bank.pt` 继承，旧筛选使用 DINO moments 和 learned fiber purity；Pool C 构建也来自历史 DINO 管线。底层样本/索引资产重建时必须沿用锁定清单，不得把“计算图无 DINO”扩大成“数据筛选全无 DINO”。血缘完整说明集中在 [03](03_SYSTEM_AND_REPRODUCTION.md)。

### 2.2 每个优化更新的真实计数（batch=128）

当前 `train_pcore_v34` / V35 重训代码对 `n_pc = int(round(batch_size * 0.15))` 做 Python round，故得 **19** Pool-C 样本，剩余 **109** 为自配对。代码真正的张量组合是：

| 来源 | 每更新张数 | `z1` 回归目标 | 内容 Q32 / Q 条件 | `y16_lcn` | `u_style` |
|---|---:|---|---|---|---|
| `train_4400` 自配对 | **109** | 同一源 latent `z_all[idx]` | 同一 train 图的 Q32 | 从同一 latent 的 `y_64` 生成 | 75% 取对应图全局 417-D，25% 取该目标派随机 K8 子原型 |
| Pool C 真画目标配对 | **19** | `pool_C.z_real[pick]` | `q16_all[pool_C.real_idx]`，是真画目标自身 Q32 | **`pool_C.y_64`**，即反向教师生成的结构/源端亮度条件 | 目标真画自身标准化 417-D 与目标派 K8 子原型仍按 75/25 随机选 |
| 合计 | **128** | — | — | — | — |

同配方的`P3_Q3_stiefel_nopc`会把19个Pool-C交叉配对换成Pool-C `real_idx`对应的同画自配对，作为0%消融；它不等同于C2。Pool C总池由[T3 reverse builder](../../../exp/v28_unified/t3_reverse.py)构建为Early Renaissance与Ukiyo-e各600个筛选后真实目标（合计1,200），`pool_C.pt`由训练脚本加载。真实目标选择先在各派880个候选中按几何分数`gray_sim_err+0.08*lcn_err`保留600。主训练每次对这1,200项有放回抽19项，因此每更新精确19/128=14.84375%。3500更新名义共448,000次训练目标出现，其中自配对381,500次、Pool C 66,500次；这是有放回训练曝光，不是448,000张独立真图。

### 2.3 目标和条件增强

- **自配对类别比例：**109 样本按派计数 `[28,18,18,18,27]`；两端弱派 ER/Uki 权重 1.5，其余权重 1.0。每第五更新切换为全部该派训练集。
- **Pool-C：**每更新从池中均匀有放回抽 19；目标派为真实目标派（Early Renaissance/Ukiyo-e）。它补充训练池中较弱两派的目标端真实潜变量，而不是声称训练池全量均匀重采样。
- **K8 条件采样：**每张训练样本先取真实 417-D 条件 `u_ex`，另取目标派的 8 个无序子派原型之一 `u_sub`；以 Bernoulli(0.75) 选 `u_ex`，否则用 `u_sub`。换言之训练中有离散原型暴露，但论文任务无需测试时参考图。K8 场景路由的推理匹配细节见 [03 系统章](03_SYSTEM_AND_REPRODUCTION.md)。
- **Q32：**在 `q16` 上加 `N(0,0.06²)`，之后逐通道减空间均值。Pool-C 与自配对遵循同一路径。
- **亮度 `y16`：**以 `drop_prob=.40` 做条件破坏：20%置零，20%经3×3 average-pool模糊，60%不模糊；随后所有非drop项（**含blur项**）都乘 `U[.85,1.15]`、加 `N(0,.03²)`、clamp `[-1.1,1.1]`，drop项再次强制为零。`y16_clean_m`只标记未drop/未blur的60%，不意味着这60%没有jitter；亮度辅助loss使用未增强的原y16目标。
- **style dropout `ds`：**每样本概率 0.15；影响 5-way one-hot 与 `u_style`，在 CFG 四分支中形成 style unconditional。
- **content dropout `dc`：**每样本概率 0.30；关闭 Q32 和亮度空间输入，并令布局尺度为 0。
- **layout scale：**若非 `dc`，均匀取 `[0.25,1]`；若 `dc` 则为 0。
- **gamma：**40% 样本固定 gamma=1；其余在 `[0.15,1]` 连续均匀抽取。
- **随机变量：**每样本独立 `epsilon~N(0,I)`、`tau~U[0,1]`。C2 主配方没有 E-Core/A3 bridge 样本掺入。

## 3. C2 历史训练目标与全部 loss

设经缩放的真实目标 latent 为 `z1`，独立标准高斯噪声为 `epsilon`，时间 `tau~U[0,1]`：

\[
 z_\tau=(1-\tau)\epsilon+\tau z_1,\quad v^*=\frac{d z_\tau}{d\tau}=z_1-\epsilon.
\]

PCore 预测速度 `v_theta(z_tau, tau, condition)`。主损失是逐样本空间/通道均方后再应用 delta=0.05 的 pseudo-Huber：

\[
 L_{\rm PH}=\operatorname{mean}_b\left[\sqrt{\operatorname{mean}_{c,h,w}(v_\theta-v^*)^2+0.05^2}-0.05\right].
\]

实现位置 [`_pseudo_huber_velocity`](../../../exp/v29_biglittle/phase1_train.py)；注意这是对 latent velocity 的鲁棒误差，不是 endpoint MSE，也不是图像感知损失。它允许大误差影响受限，避免单纯 L2 被残差尾部主导。

另有从预测速度还原 endpoint 的弱亮度结构项。代码先

\[
\hat z_1=\operatorname{clamp}(z_\tau+(1-\tau)v_\theta,-5.5,5.5),\qquad
\hat y_{16}=\operatorname{LCN}_3(\operatorname{AvgPool}_{4\times4}(Y_{64}(\hat z_1))),
\]

其中 `Y64` 使用缓存亮度投影和 `project_latent_y16_lcn` 路径，目标 `y16` 为实际训练条件（未增强的 `y16`）。亮度监督只在同时满足 `tau>0.25`、未 content dropout、`y16_clean_m=true`、`gamma>0.75` 时有效，逐样本取均值绝对误差后按有效样本数归一：

\[
 w_b=\mathbf1\{\tau>0.25\}(1-dc)y_{clean}\mathbf1\{\gamma>0.75\},\quad
 L_{Y}=\frac{\sum_b w_b\operatorname{mean}|\hat y_{16}-y_{16}|}{\max(1,\sum_b w_b)},\quad
 L_{main}=L_{PH}+0.10L_Y.
\]

训练步backward前对每个microbatch的`L_main`除以accum，再累积梯度。需要精确区分：PHuber的equal micro平均等于全batch逐样本平均；但亮度项先在每个micro里以该micro有效掩码数量归一，再对各micro平均，**不等于全batch有效样本统一加权**。由于batch固定按派拼接，改变micro/accum可能同时改变亮度辅助损失的类别权重和优化轨迹，所以它并非严格纯性能开关。

### 3.1 每两步一次的高 `tau` endpoint Patch-SWD

训练没有在每个样本上施加RGB裁判。每个偶数optimizer update，从当前batch里挑出`tau∈[0.60,0.95]`且未`dc`的样本，最多**6**张；少于2张时跳过SWD。**实现是`pick=hi_idx[:6]`，不是随机均匀抽6张。**完整batch按ER28→Imp18→Min18→Roc18→Uki27→PoolC19固定拼接，因此稀疏RGB损失倾向batch前部，尤其ER；Pool C处在最后，只有前109样本中符合high-t条件不足6张时才有机会进入critic。当前代码事实应保留在报告中；若以后改成打乱或按派分层抽取，是新的训练干预，需独立控制实验。反演endpoint`z1_hat`后，用冻结S10 decoder（BF16）解码到`[0,1]` RGB，并与对应`z1`的S10 decode比较。图像支路使用冻结VGG16、ConvNeXt-Tiny和Oklab/Haar特征，不调用CSD/DINO/CLIP/LPIPS评测裁判。

实现 `MultiScalePatchSWDExtractor(n_slices=64, seed=SEED_V29+303)`（单次投影种子 `20261432`），四尺度 SWD 权重为 `1.1*RGB-3x3 + 0.35*ConvNeXt S1 + 0.45*S2 + 0.55*S3`。预测与目标特征均为 patch/token 分布的一维投影排序距离。加权端点损失完整公式为：

\[
L_{pix}=0.25L_{mom}+0.25L_{VGG\text{-}SWD}+0.32L_{CNX\text{-}SWD}+0.12L_{Haar}.
\]

`L_mom`是归一化VGG/Oklab descriptor的Smooth-L1 (`beta=.20`)。Oklab 27-D统计取当前512px RGB并乘3；VGG输入另缩至256px，计算relu1_2/relu2_2/relu3_3/relu4_3通道均值和标准差，再加relu2/3/4的48-rank投影Gram（各Gram上三角signed-sqrt）。mom scale预先用每派core样本前10个latent（最多50）计算descriptor标准差并逐维clamp至`.03`。

`L_VGG-SWD`使用relu1_2/2_2/3_3的16×16 pooled tokens，每层各64维随机投影，projection由对应维度的随机高斯矩阵QR正交化得来；每个偶数step使用`seed=SEED_V34+9000+step`，相同seed/update下可复现。各投影排序tokens后取平均绝对差，最后三尺度取平均。`L_CNX-SWD`的RGB 3×3 patch stride4后再每4个token抽1个（1024 tokens）；stage1的64×64 tokens同样每4抽1（1024），stage2 32×32=1024，stage3 16×16=256；各尺度用64个固定随机单位投影并比较一维边缘分布。`L_Haar`为两层Haar的六个LH/HL/HH对数能量特征，分别以第二层LL方差归一后取L1。CNX投影seed=`SEED_V29+303`。定义见[`UnnormalizedVGGFeatureExtractor`](../../../exp/v19/fiber_duality.py)、[`MultiScalePatchSWDExtractor`](../../../exp/v20/submode_patchswd.py)和[`haar_signature`](../../../exp/v27_single/train_prism1plus.py)。

为防止稀疏图像损失压过全量 FM，代码分别计算主损失梯度范数 `||g_main||` 和高 t SWD 梯度范数 `||g_pix||`，令

\[
 s=\min\left(2,\frac{0.25\lVert g_{main}\rVert}{\max(\lVert g_{pix}\rVert,10^{-6})}\right),\qquad
 g_{total}=g_{main}+s\,g_{pix}.
\]

然后全模型梯度裁剪到 norm 1.0，再做一次 AdamW 更新。故 SWD 在此不是固定系数混入每步均值的普通主损失：它隔步出现、最多 6 张、梯度范数目标不超过主项的25%；当pix梯度很小时最多放大2倍，不能因此把该loss看成固定权重。高 t 梯度按 microbatch 顺序累加；梯度比较每个样本均等权重。参考 [`run_pcore_train_step`](../../../exp/v34_frontier/train_common.py)、[`_HighTEndpointSWDCritic`](../../../exp/v29_biglittle/phase1_train.py)、[`PixelBridgeV28`](../../../exp/v28_unified/student_models.py)。

### 3.2 指定不进入最终 C2 的目标

最终 C2 没有 LPIPS / DINO / CSD / CLIP 训练损失，没有风格分类 loss，没有 E-Core endpoint bridge。V34 `analytic_mode='A0'`，普通 FM 从 `tau=0` 高斯噪声路径拟合真实 latent；A3 是冻结模型的推理输入解析校准。不要因 `D_merged` 分支的实现而把 bridge 目标写到最终配方。详见第 10 节。

## 4. C2 历史优化、学习率、EMA、随机种子与 checkpoint

| 设置 | C2 代码值 / 状态 |
|---|---|
| optimizer | `torch.optim.AdamW` |
| 初始 lr | `3e-4`（Stage C 默认） |
| betas | `(0.9,0.99)` |
| weight decay | `1e-4` |
| warmup | 前200更新`lr=3e-4*step/200`，首步`1.5e-6`，第200步`3e-4` |
| scheduler | 更新 200 后余弦降至 `2e-5`；`frac=(step-200)/(3500-200)` |
| effective batch | 128 样本 / optimizer update |
| 梯度累积 | Stage C 代码：24GB GPU 按 dim208 设 micro64 × accum2；代码限额 12GB max micro32，8GB max micro16；实际取值还受 `tier_micro_accum` 运行环境限制 |
| SWD micro | 24GB GPU `swd_micro=6`（dim≤224）；低显存 tier 为 2 |
| 主干 EMA | 初始化为在线模型副本；每 optimizer update `ema.lerp_(online,0.004)`，约等效指数平均 `β=0.996` |
| 梯度 clipping | `clip_grad_norm_(...,1.0,error_if_nonfinite=True)` |
| 精度与 kernels | 主干 BF16 autocast；TF32 开启；cuDNN benchmark 开启；训练缓存及损失标量主要 float32 |
| core / Pool C 比例 | 109 自配对 + 19 Pool C，每步精确 |
| 数据 RNG | 由当时 Stage C 代码推导 `seed_offset=200`; `seed_all(SEED_V34+200)=20261334`，`SEED_V34=20261134`；C2 权重 cfg 未单独保存 seed。core/style cache 和预构建资产另有各自 seed，完整随机流不等于单一该值 |
| checkpoint 周期 | 每 500 更新 atomic save online、EMA、optimizer state、step 和 cfg；最终权重只保存 EMA、cfg、step、时间和峰值显存 |

**精确计数边界：**Stage-C 运行代码中 batch=128 推导 micro64×2、swd_micro=6；但所存 C2 `arm_report.json` 没记录 micro/accum/swd_micro，只记录完成时间和 `peak_vram_gb=7.248`。论文历史总结将 64×2 / swd_micro6 报告为 V35 44M 重训消融设置（P3/P4：约 41.5–41.6 分钟、约18.95GB）；它们不应被写成由 C2 原始 checkpoint manifest 直接实证的测量。代码静态默认也不等于历史运行 runtime 实际所取 tier。若要重建训练，只能将 Stage-C 调用参数、当前 `tier_micro_accum` 实现及真实 GPU 状态一起固定并存入新 manifest。

### 4.1 EMA 与续训恢复特别警示

C2 最终权重包只有 `ema,cfg,step,train_min,peak_vram_gb,nodino`，没有 online model、optimizer 或 scheduler 状态。分阶段过程中的临时 `*_resume.pt` 才含 model/EMA/optimizer。P5 把 C2 EMA 作为重新初始化的续训起点，先用 AdamW 100 更新预热（记录 lr `1e-5→6e-5`，余弦至 `1.5e-5`），因此 4500/5500/7000 对照**不是**原始 3500 训练轨迹不中断地延长。P5 证据能说明这次 EMA 重热身续训质量退化，不能推出完整 optimizer state 下继续训练必然更差。

运行时产物本地核验：[`C2 arm_report.json`](../../../runs/v34_frontier/stage_c/C2_44m_q32/arm_report.json)；需要训练恢复能力时应从启动起保存 optimizer、scheduler、online、EMA、RNG（Python/NumPy/CPU/CUDA）、数据采样状态及源码版本/哈希，不能只保存最终 EMA。

## 5. 历史训练资产和 conditioning 的算法定义

### 5.1 Q32：正交商用于丢弃聚合通道相关而保留粗空间布局

内容资产来自冻结 ImageNet ConvNeXt-Tiny Stage-3 (`features[:6]`, 384通道，256→16×16)，灰度图复制成 3 通道送入。Stage-3 特征逐样本在 16×16 空间按通道中心化/方差标准化，再作 channel-direction 球面归一并空间去均值。只用 train_4400 采样的 token 计算中心化 SVD，取前 32 维右奇异向量作为固定 W。每张图先 `F=WᵀX`，空间去均值，然后计算 `F=UΣVᵀ` 并取 `Q=16 U Vᵀ`；所以每样本 `QQᵀ/256=I_32`，单位二阶 Gram 被完全固定，减少聚合二阶通道 Gram 对画派的直接携带。

上述唯一极分解/商解释需要投影后矩阵F满行秩；秩亏时应按实现的SVD数值行为单独处理，不把理论命题的唯一性无条件推广。它**不**删除全部空间语义：linear/MLP spatial probe仍可从Q32识别画派。因此论文主张应限于“二阶Gram通道相关性被约束/商掉”，不能说Q32彻底无风格空间信息或成为纯内容特征。实现[`stiefel_polar_quotient`](../../../exp/v21/stiefel_ref_cache.py)、[`cnx_layout.py`](../../../exp/v32_nodino/cnx_layout.py)。

### 5.2 K8 417-D 全局风格向量与训练/推理两种路由

原始417-D描述是`Oklab(27)+Haar(6)+RGB-CNX stage3 mean(384)`，只用训练集估计`raw_mean`/`raw_std`（std floor=.01）后标准化。每派180张core样本将417-D向量L2归一化后做球面KMeans（35 iterations，seed=`SEED_V32+sid`），每簇保存标准化向量的均值作为8个原型，**保存的均值未再次L2归一化**；场景质心则L2归一化。每第五更新自配对109项从该派全量集抽，其他四更新全部从core抽，并非每个batch混80/20。每张训练目标以75%几率用该图自身风格向量，否则随机从目标派8个原型抽一个。P-Core内部将`u_style`按L2归一并乘2后进condition MLP。推理时根据source coarse scene与目标派8个`sub_scene`余弦相似度选择原型；匹配由[`match_cnx_k8_submode`](../../../exp/v32_nodino/cnx_layout.py)实现，Haar两级六band与银行构建的完整参数见[03 §2](03_SYSTEM_AND_REPRODUCTION.md)。

没有采纳 V34 里实验过的 continuous per-instance kNN conditioning：B1 inst417 / B2 inst1101 增加样本级变化，但 matched-C 前沿都低于离散 K8；原因与结果见 [`stage_b_report.json`](../../archive/README.md)。

## 6. 历史采用理由（为何当时选择 C2）

C2 是 V34 Stage C 四臂同训练目标、数据量与 3500 更新的 capacity×adapter 析因结果，而不是“最大的自然胜出”：

| 臂 | 架构 | 参数 | 匹配内容 `C=.50/.61/.70` 平均 `ΔDINO-S` vs C0 | 其他指标 / 结论 |
|---|---|---:|---:|---|
| C0 | 22.29M + Q32 | 22.29M | baseline | 容量较小 |
| C1 | 22.29M + 6.98M S2 adapter | 29.27M | **−.0087** | matched-C Top-1 平均 −4.29pp |
| **C2** | **44.54M + Q32** | **44.54M** | **+.0010** | Top-1 平均 +2.86pp；s150 达 91.17%，tau0=0 也达 73.67% |
| C3 | 44.54M + 7.17M S2 adapter | 51.71M | **−.0111** | Top-1 平均 −0.59pp；s085 的 DINO-S/Top-1 显著回退 |

C2 对 C0 在 `s085` 的配对 600 Cross 任务差异是 `ΔC=+.0059`、`ΔDINO-S=−.0031`、`ΔTop-1=+1.33pp`（Top-1 CI 含0）。所以早期固定工作点的风格相似度没有全面提升。其主要容量证据是固定 C 曲线：`C=.50` 的 Top-1 `+5.11pp`，`.61` `+2.92pp`，且扩大生成器后强风格端明显更有判别性；C1/C3 说明把较细的 32×32 语义 Adapter 联训进来反而压低匹配-C 前沿。Stage-C 的训练臂机器结果与统计在 [`stage_c_report.json`](../../archive/README.md)。

后续 P3/P4 对 Stiefel 和 Pool C 的专门析因加固了选择，见下一节；最终 44M 采用 Stiefel Q32+15% Pool C。不是所有结论都能彼此拼接成一个无泄露 holdout：最终使用 test750 校准或决策的地方需在四章证据协议里区分。

## 7. 主配方的后续 44M 复训消融

V35 P3/P4 使用共享 `train_44m_ablation` 再训练 C2 规格作为消融框架。它们有明确训练数，但并不更改论文主权重 identity；C2 本身就是 Q32+15% Pool C。P3 Q0 复用 C2，Q1/Q2/Q3 用 V35 新 seed 重训；P4 再以第二随机 seed 比较 Stiefel 与 channel-wise whitening。

| 问题 | 已实测结果 | 解释 |
|---|---|---|
| 为什么 Stiefel、不是 channel whitening / raw PCA？ | P3 `s100`：Stiefel `C/S/Top1=.5628/.5570/69.00%`；Whiten `.5927/.5417/64.17%`；PCA `.5960/.5374/63.00%`。在相同旋钮但各臂 C 不同，应优先看 matched-C；Stiefel 在高目标风格段持续提高 Top-1。P3 gram probe 5-way：Stiefel 20.67%，whiten 95.67%，PCA 95.00%（随机机会20%）。P4 第二 seed 同向：R0 Stiefel vs R1 whiten 在 s085、s100、s125 的 Top-1 分别 +2.33/+6.67/+5.17pp，CI 均排除0。 | 强支持 Stiefel 消除聚合二阶 Gram 泄漏，跨 seed 方向一致；spatial probe Stiefel仍76.33%，因此不是“无风格布局”。 |
| 为什么 Pool C 15%？ | Stiefel 固定对照 Pool C 15% vs 0% self-match。s125 Top-1 80.83% vs 78.17%；s150 91.83% vs 88.83%；Same150 s150 98.0% vs 94.0%。从 paired CI 看 s085/100 的部分 Top-1 CI 含0，s125 对照有 +2.67pp CI `[+.50,+4.83]`。 | 益处集中于高强度与弱派监督，支持保留15%；并非所有内容点都获显著改善。P3中15%臂复用C2、0%臂重训seed不同，因此不是无seed混杂的完美factorial比较。 |
| 为什么用 Pool C 的真实最终 latent 而不使用预测伪终点？ | 本配方实际 `z1=pool_C.z_real`，而 pool builder保存了真实 `z_real`、反向合成 `z_syn`、正向教师 `z_fwd` 和同派错配 `z_shuf` 供因果控制。最终 C2 指定 `z_real`。 | P-Core 以训练域真实目标作为终点，避免学生把教师合成伪影写入目标分布；这是方案结构，非在 C2 同时优化各池字段得出的独立效果量。 |
| 为什么仍用 k8 而不用 continuous instance？ | Stage B：相较离散 K8，inst417 matched-C mean ΔS=−.0129；inst1101=−.0128；s085 Top-1 分别低约2.50pp / 0.17pp，B1 CI 显著低；B2整体 matched-C 也未胜出。 | 连续向量对视觉变化更丰富，但当前网络/训练下丰富度没有转化为更好的可判别前沿。 |

P3/P4 的结果数据见 [`p3_stiefel_poolc_report.json`](../../archive/README.md)、[`p4_seed2_report.json`](../../archive/README.md)。P3的Q1/Q2/Q3消融seed=20261135，P3 Q0复用C2 seed=20261334；故0% vs 15%不是匹配seed比较。P4两臂共同第二seed为`seed_offset=999`即20262134，更干净地确认Stiefel相对白化的方向。P3/P4重训耗时约41.5min、峰值约18.95GB，是后续44M消融的实录；不得替代C2原权重manifest的44.34min / 7.248GB。

## 8. A3：冻结后的解析重绘起点，不是 P-Core 学到的模块

P-Core 工作在条件 flow 的起点来自 E-Core 草稿 `z_E`。A3 无参数，训练后用训练池逐派统计量将草稿低频亮度与色度分布解析对齐，保留亮度高频结构：

1. `P_Y` 是从亮度投影估计的 rank-1 投影，`P_C=I-P_Y` 是 3-D 色度子空间。对 `P_Y z_E` 用可分离 Gaussian `19×19`、`sigma=4.5` 做 reflect-padding 低通，分解 `L_low+L_high`。
2. 将 `L_low` 投影到 `P_Y` 主方向单位向量 `u_y`，匹配目标画派的训练集低频亮度标量均值/平均单图空间标准差：`s_low'=(s_low−μ_src)/σ_src*σ_tgt+μ_tgt`，再加回原 `L_high`。
3. `z_c=P_C z_E` 按每通道、每幅图的 latent 空间均值和标准差，匹配该目标派训练池均值、平均单图空间标准差，再投回 `P_C`。
4. 输出 `z_A3=z_E+alpha_y ΔL_low+alpha_c ΔP_C`；锁定 `alpha_y=alpha_c=1.0`。source high-frequency `P_Y` 不被 A3 改变。

A0/A1/A2/A3 因果扫描匹配-C 平均 `ΔDINO-S vs V32` 分别 `+.0054/+ .0059/+.0144/+.0154`，故锁定全量 A3；A2 单用色度会使部分 Minimalism 色度过强，组合 A3 则平衡亮度与色度。固定 C2 在 s085/s100 上加 A3 后 DINO-S +.0089/+.0086，Top-1 +3.33/+2.83pp（配对CI在 V35 P1 报告中）。A3 影响 P 的初始 latent，不作为一个要训练或求梯度的网络，也不套到 E-only 原生输出。实现 [`stage_a_startpoint.py`](../../../exp/v34_frontier/stage_a_startpoint.py) 和 [`build_pcore_startpoint`](../../../exp/v35_final/__init__.py)。

**主张边界：**A3 参数扫描最初参考了 `test750`，而 P6 在 `train_calib_300` 再校准 `ws/wc/dtau/steps` 未触碰 test。后者不能反向消除 A3 对测试集的前期选择。交接报告将其定义为“论文所用协议内的 test750 选型”，不称为全程零触碰 holdout。

## 9. 训练形成的模型如何在采样时工作（四分支 CFG）

gamma使网络将Q32与其4×平均池化后上采样、去空间均值的粗代理按`gamma*Q32+(1-gamma)*Qcoarse`混合；训练态还给粗代理加`(1-gamma)*0.10*N(0,I)`。注意代码先将噪声加到Qcoarse再乘`1-gamma`，故最终混合Q中的噪声实际幅度为`0.10*(1-gamma)^2`。亮度条件乘gamma，随后layout_scale控制Q32和y16的注入幅度。因此gamma从1变小会把布局从16×16条件渐变成4×4构图骨架。style/content dropout允许一个共享网络在四种条件开关下执行：

| 速度项 | `drop_style` | `drop_content` | 解释 |
|---|---:|---:|---|
| `v_sc` | 0 | 0 | 完整目标风格 + 内容布局条件 |
| `v_s0` | 0 | 1 | 目标风格，无内容结构输入 |
| `v_0c` | 1 | 0 | 无目标风格，有源内容布局 |
| `v_00` | 1 | 1 | 风格与内容都关闭 |

运行时将四组条件沿 batch 维拼为 4B，一次模型前向获得四场速度后组合：

\[
v=v_{00}+w_c(v_{0c}-v_{00})+w_{s,j}(v_{sc}-v_{0c})+w_{sp,j}(v_{s0}-v_{00}).
\]

阶段进度 `g=clip((p−.35)/.35,0,1)`，其中 `p∈[0,1]` 是 solver 进度；`w_s,j=w_s−.6g`，`w_sp,j=w_sp(.4+.6g)`，保证风格方向和纯风格对比随时间变化。若 `rescale_phi>0`，以完整条件 `v_sc` 的样本空间 std 和组合速度 std 做线性 rescale。P6 锁定是通过 [03 章](03_SYSTEM_AND_REPRODUCTION.md) 的 schedule 表给出实际各工作点系数；不要用 V29 phase1 的 `PHASE1_PROBES` 常量或 `default_knob_schedule` 旧 knot 表替代 V35 锁定表。

起点为 `z_tau0=(1−tau0)epsilon+tau0 z_A3`；当 `tau0=0`，E/A3 起点完全不影响 P 的初始状态（代码已验证该不变量）；当 `tau0=1`，就是草稿点。积分器 6 名义步的首步为 midpoint，随后二阶多步 DPM-2M，故实际 **7 次** `_vel`；每次包含四分支，即 28 次单条件等价 P 前向，此外 E draft 另计1次。不要把“6名义步”写成“6次 P forward”。实现 [`integrate_v33_trajectory`](../../../exp/v33_semantic_control/models.py)。

## 10. 明确判负/未纳入最终 P-Core 的路线

### 10.1 训练中混入 E/A3 bridge：D_merged 负例

V34 `D_merged_winner` 保留 A3 与 44M，但把 35% 非 content-drop 样本改成从随机 source latent 产生 E/A3 draft `z_start`，采样 `tau0∈[.60,.80]` 的桥接路径，并将 target velocity 替换成 `(z1-z_start)/(1-tau0)`。这不是 C2。因 `1−tau0∈[.20,.40]`，差值残差被约 2.5–5 倍放大，Pseudo-Huber 约从 `.82` 升到 `1.25`，生成质量判别力下降；Stage D D_merged 在 s085/s100 Cross600 Top-1 45.0/59.17%，而同体系 C2+A3 当时为约53.0/68.17%，DINO-S、Same150 也损失。结论：保留常规干净 Noise-to-Data FM 训练；A3 在冻结网络推理使用。细节见 [`V34_FRONTIER_REPORT.md`](../../archive/README.md) §Stage D。

### 10.2 V33 细粒度结构 Adapter / Q64+

Stage C 的 C1（22M+6.98M adapter）与 C3（44M+7.17M adapter）均降低匹配-C 前沿；V33 单独的 Q64+/32×32结构支路也未胜 Q32。最终 C2 不加载该 adapter、不使用 32×32 或 64×64源空间控制来“保布局”。错误不是结构条件普遍有害，而是更细粒结构进入这个损失/Flow 网络并没有对目前 Pareto 目标提供收益，反而容易把内容形状约束成源风格信号。

### 10.3 Pool C 0% 对照、白化/PCA与连续风格向量

0% Pool C 在强风格与 Same150端低于15%配方；Whiten32/PCA保留强烈 Gram 风格可辨性；V34 continuous instance 417D/1101D 路线的 matched-C frontier 低于离散 K8。证据细节见第7节和归档 JSON。以上为已实测负/弱结果，不把“还没按另一种 seed/另一种目标重训”表述成普遍不可能。

## 11. 归档调参建议与当时证据等级

> 本节候选实验是 2026-11-29 的研究建议，已由当前结项目标取代，不是当前训练队列。

建议首先针对 P8/P9 报告仍暴露的弱点开展**少量高价值控制实验**，避免再次无目的扩宽架构搜索。模型仅在 Core-5 闭集条件内受训；本章数值只说明该设置。

| 优先级 / 变量 | 建议操作 | 为什么值得 | 证据状态 |
|---|---|---|---|
| P0 — 先修复可复现性 | 从一条新 run 起保存 complete resume，包括在线权重、EMA、optimizer、精确 scheduler状态、RNG、多池采样索引、配置、源码和全部资产 hash；固定 GPU / 精度 / micro 与 CUDA kernel 开关 | 当前 EMA checkpoint 无优化器，不足以严谨延长训练；Pool C / 资产与动态微批需确定性锁定 | **工程建议，未运行**；保留现有参数先做复现 run 与单步 hash核验 |
| P1 — endpoint SWD抽样顺序 | 原`first6`对比一个`random6`候选；有必要再试`stratified6`。先只改选择索引，其他门限/频率/投影seed/梯度封顶固定 | 当前batch按派拼接，high-t critic偏向前部ER，Pool C几乎不进入pixel监督；随机/分层是否改善整体纹理或削弱弱派均需测 | **顺序偏置由源码核实**；修改训练采样**未实测** |
| P2 — 弱画派配比 | SWD取样结论明确后，固定batch128，局部10/15/20% Pool C先导；确需隔离有无配对作用才再加0%。不同时改池规模或筛选器 | 15%主要收益在s125/s150；s085 ER/Uki弱；当前0/15比较有seed混杂 | **15% vs 0%已测**；邻近比例**未测**；具体门见[04 §7](04_EVIDENCE_AND_TUNING.md) |
| P3 — 重新评估时长/EMA | 在已带完整resume的新轨迹中，先保存3000/3500/4000/4500在线与EMA；独立train-only校准有趋势再延长，关键候选第二seed复验 | P5重热身到7000退化不能证明所有更长连续训练都无效 | 指定重热身对照**已实测**；新轨迹**未实测** |
| P2 — endpoint SWD 开关/频率 | 在其他项完全固定下比较隔步SWD、每4步、每步及关闭；分别测不同高t窗口 `[.60,.95]` 与 `[.75,.95]`，保留现行梯度范数封顶；两 seed 验证 | C2/P3 recipe整体已有SWD，未见该loss自身的factorial消融；它可能改善局部纹理，也会改变优化方差和训练开销 | **SWD机制用于当前配方**；本组开关/频率扫描**未找到实测** |
| P2 — Pool-C target契约 | 分开改变一个因素：z_real↔z_fwd；条件 y16 合成源↔目标真实；在有标签限制下保留 q32 真实目标和同一 real_idx。预注册目标/条件契约，不做全组合巨矩阵 | 现实现是 `z_real + real-target Q32/u + synthetic y16`; 上游池同时保存 real/fwd/shuf，可以开展成对干预 | **当前契约已实现**；上述替换的 P-Core 配对对照**未确认执行** |
| P3 — 推理/积分性能 | 优先复用P6的4/6/8步和部署Fast-5，不重复全扫；若需隔离Euler首步，固定名义步数与其他调度只改startup，hook记真实调用数 | P6四步score−.00053、八步+.00027；**六步+wc×1.2+dtau−.05的组合**+.00416，不是六步单因素收益。Fast-5（Euler首步+五步）已有完整test750：三档通过，s1 Same150严格门不确定 | P6与Fast-5组合**已测**；固定总步数只改首步的独立贡献**未隔离**，高阶调度未测；[部署证据](../optimization/RESULTS.md) |
| P3 — 强度工作点/逐派门控 | 为实际产品用途在训练集缓存和无触碰holdout上预注册内容保留阈值；按目前失败画派优先最小改动的 per-style schedule或均衡 sampler；若修改测试目标，需要同时比较5派而非只看总体 Top-1 | s085弱派显著失衡，s150端可恢复；任何只抬平均Top-1的改动可能扩大风格/内容牺牲 | 当前统一强度轨迹及分类结果**已测**；逐派自适应 **未测** |
| P4 — 容量/条件布局 | 除非新监督机制先有 train-only支持，否则不优先扩到 base_dim240，也不把 Q64/32 high恢复到主干；如果重新测试，应同训练步/样本噪声/监督、2 seed及预先注册的资源预算 | 58.04M Unified共享单干对照在 s1.0/1.25/1.5的Top-1分别低 CLEAVE双核+12.17/+18/+16.50pp；Q64 S2 也低于 Q32+C2 | **限定的等参数共享对照和 adapter factorial 已测**；“所有共享架构普遍失败”未证明 |

### 归档的研究建议（已由最终收束目标取代）

下述内容保留为 2026-11-29 的专家建议记录，不是当前项目待办或授权训练计划。最终收束阶段以保留 HELIOS 当前闭包、清理退役资产、运行有界 warm-start smoke 和核验重建链为目标。

历史建议曾提出先补齐资产、完整 resume、train-only校准与独立holdout，再做 baseline/random6 候选并视趋势延长训练。该研究提案已归档，不作为本轮执行步骤。

SWD取样效果明确后，才考虑10/15/20% Pool C局部先导或一个loss扰动，保持单因素。原0%负/弱结果优先复用，不默认再开八个完整训练臂；池内Real/Fwd与brightness替换、训练时长或容量属于后续独立问题。所有候选按[04 §7–8](04_EVIDENCE_AND_TUNING.md)的预算/停止门执行，不能用train loss下降代替图像质量。本次没有启动这些训练。

报告中的优先建议不是预测必然增益；每项都注明“已实测”或“未实测”。对论文现在采用的主权重，本次不修改 checkpoint 与推理配方。

## 12. 代码/数据证据索引

| 主题 | 文件 |
|---|---|
| V34 Stage C 四臂矩阵与调用 | [`stage_c_capacity.py`](../../../exp/v34_frontier/stage_c_capacity.py) |
| C2 最终训练、采样、增强、optimizer、EMA、损失梯度平衡、resume | [`train_common.py`](../../../exp/v34_frontier/train_common.py) |
| P-Core 拓扑与四条件前向 | [`pcore_model.py`](../../../exp/v29_biglittle/pcore_model.py) |
| 历史训练默认值、Pseudo-Huber、亮度 dropout、endpoint SWD critic、22M阶段初始代码 | [`phase1_train.py`](../../../exp/v29_biglittle/phase1_train.py) |
| ConvNeXt Stage-3 与 K8 资产构建 | [`build_cnx_assets.py`](../../../exp/v32_nodino/build_cnx_assets.py) · [`cnx_layout.py`](../../../exp/v32_nodino/cnx_layout.py) |
| Stiefel 极分解 | [`stiefel_ref_cache.py`](../../../exp/v21/stiefel_ref_cache.py) |
| Pool C构建 | [`t3_reverse.py`](../../../exp/v28_unified/t3_reverse.py) |
| A3 train-only先验、解析起点 | [`stage_a_startpoint.py`](../../../exp/v34_frontier/stage_a_startpoint.py) · [`common.py`](../../../exp/v35_final/common.py) |
| 四分支 CFG / DPM-2M midpoint首步 | [`models.py`](../../../exp/v33_semantic_control/models.py) |
| 训练时长、推理调参、审计锁定 | [`p5_p8_finalize.py`](../../../exp/v35_final/p5_p8_finalize.py) |
| V34 capacity×adapter实测 | [`stage_c_report.json`](../../archive/README.md) |
| V35 Stiefel/Pool C/seed2实测 | [`p3_stiefel_poolc_report.json`](../../archive/README.md) · [`p4_seed2_report.json`](../../archive/README.md) |
| P5 时长/EMA证据 | [`p5_duration_report.json`](../../archive/README.md) |
| P6推理超参和不变量 | [`p6_hyper_report.json`](../../archive/README.md) |

所有训练当前在五类闭集训练集和对应缓存的契约内；对资产血缘、留出划分、paper中哪些数来自哪些跑次和外推限制，统一见[03系统章](03_SYSTEM_AND_REPRODUCTION.md)与[04证据章](04_EVIDENCE_AND_TUNING.md)。
