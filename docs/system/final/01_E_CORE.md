# E-Core 历史专篇：V32 监督血缘与训练记录

> **状态：历史记录，现行权重已由 E00 取代。** 当前采纳模型是 `E00_pixel4_frozen`，2800 updates、EMA β=.994，SHA-256 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35`。本章记录 V32 `ECore_NoDINO` 的训练血缘和实现审计，不作为 E00 的训练请求或权重说明。E00 的现行身份、恢复状态和启动命令见[最终配方](../../training/V35_PRODUCTION.md)与[采纳记录](../../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)。

**核查日期：2026-11-29。** 本章只描述当时的 V32 E-Core：`runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt`，不把 V28 Adv1NFE、V29 E、V36/V37 Reference E 或 One-shot 模型当成该权重。它现已被采纳 E00 取代。

## 1. 历史 V32 结论：当时训练了什么

V32 历史 E-Core 是从随机初始化训练的 `UnifiedHybridUNet`，11,131,268 个可训练参数；其训练入口为 [`train_ecore_nodino.py`](../../../exp/v32_nodino/train_ecore_nodino.py)。该 checkpoint 实测 `step=2800`、`arch="unet"`、`nodino=true`，只保存 EMA、类条件统计、解析 latent priors 和模型元信息，没有 online weights、optimizer、EMA shadow 更新前状态、D/G、采样 RNG state 或中途 resume checkpoint。它已由 E00 取代为现行权重。

“Zero-DINO”准确地描述了 V32 E **学生的表征、训练前向和部署前向**：学生接收灰度 ConvNeXt Stage-3 Stiefel `Q32`、Zero-DINO 417-D 类风格统计以及结构图，不调用 DINO 特征，也未从 DINO 训练的 E 权重 warm-start。但其监督目标池 `pool_V22_clean.pt` 是由 **V22 Peak1500 + P1 生成**的；`V22CleanTeacher` 在产生伪标签时显式消费 `dino_16` 和 V19 的 fiber/style features。因此不能把本权重说成“教师、伪标签、学生训练和部署所有祖先都完全不含 DINO”。训练目标是由有 DINO 祖先的强教师生成，学生则以新初始化、无 DINO 条件重新拟合该目标。完整 lineage 在第 5 节。

| 核查项 | 已确认事实 | 对复现/结论的影响 |
|---|---|---|
| 模型 | V32 `UnifiedHybridUNet(stats_dim=417)`，11,131,268 参数 | 历史检查点与 class shape 一致 |
| 初始化 | 训练代码构造新模型；未加载学生预训练权重 | “student 从头训”成立；不意味着伪标签从头或无 DINO |
| 优化步数 | checkpoint `step=2800` | 是实际 checkpoint 元数据，不只是函数默认值 |
| checkpoint 权重 | EMA state；EMA 更新系数 `.006`（等效 EMA beta `.994`） | 部署/质量报告使用 EMA；没有当前在线模型对照 |
| 有监督前向 | latent Huber + Haar 高频 + S10 感知/结构项 + 渐进 adversarial generator 项 | 四者在同一训练方案中组合，不能把总体成绩单因果归给单一项 |
| 学生 Q32 / style | CNX Stage-3 灰度 Q32；417-D Oklab+Haar+RGB-CNX 类统计 | 当前学生前向和部署不需要 DINO |
| 伪标签血缘 | V22 Peak1500 + P1；老版本 `dino_16` / fiber 条件 | DINO-free student ≠ DINO-free teacher supervision |
| 当时的完整复训条件审计 | E checkpoint 和 V32 CNX 资产在本地；V18 原始训练 cache、V19 foundation cache、V22 pool 在该快照中缺失 | 不能据该快照推断当前缓存状态；以新的资产重建登记为准 |
| 官方实际训练时长/显存 | E 报告没有单独保存这两个值 | 不从相邻 P-Core 的 27.14 分钟 / 16.19 GB 倒推 E 数值 |

该 V32 EMA 检查点的历史 SHA256 为 `9e226f6f8d1fc82f5aaf4d0f74954447008355f58b50080171fc89f4283535dc`，原始文件大小记录为 **44,586,942 bytes**（约44.6 MB / 42.5 MiB）。这不是 E00 的身份或当前保留状态；后者以采纳权重记录和资产清单为准。

## 2. E-Core 在系统里的角色与数学接口

E 不是把 44M P 缩小后的替代，也不是只做 palette matching 的静态滤镜。它拟合一条目标画派条件的单步 latent 编辑曲线，并作为高内容档独立出口；进入重绘区时，它输出带目标风格信息的 draft，A3 做解析校准，P 再补强纹理。E 的主要价值之一是改变 P 的起点落在哪个目标流形区域。它不应在 E 的原生 `forward` 内硬编码 P 的 A3 操作。

训练/生产接口由 [`UnifiedHybridUNet.forward_latent_opt`](../../../exp/v28_unified/student_models.py) 定义：

| 张量 | 规格 | 含义与来源 |
|---|---|---|
| `source` | `B×4×64×64`, float | SD latent 缩放空间 `encode()*0.18215`；训练来自已缓存的 `train_4400` latent，部署由 A0 编码 |
| `c64` | `B×4×64×64` | 只含亮度结构的 LCN / Sobel / Laplacian，生产图由 `rgb_to_structure_64` 得到 |
| `q32` | `B×32×16×16` | 灰度 ConvNeXt-Tiny Stage-3 tokens 投影到训练集拟合的 32-D PCA frame，再逐图 Stiefel 极分解 |
| `tid` | `B` 个整数，0–4 | 目标类：Early Renaissance、Impressionism、Minimalism、Rococo、Ukiyo-e |
| `strength` | `B` 浮点数 | 训练用强度 λ；精确 0 恒等，0–1 控制跨强度编辑 |
| `raw_stats` | `5×417` | 从 train split 构造的五类标准化风格统计，在前向中索引 `tid` |
| `priors` | `P_Y`,`P_C`,`mu_c`,`std_c` | 从训练 latent 估计的 luminance/chroma 分解及目标色度矩 |
| `noise` | `B×4×64×64` | 标准正态随机噪声，仅作为弱噪声通道；不是 E 的多步初态 |
| 返回 `z_E` | `B×4×64×64` | 同一 scaled latent 空间，可直接交给 S10B，或给 A3/P |

记 `a=λ`，`Align_C(z_s,y_t)` 表示沿低维 chroma 子空间向目标画派 `mu_c/std_c` 统计对齐的 latent，前向先构造：

\[
z_0 = z_s + 0.35a(\operatorname{Align}_C(z_s,y_t)-z_s),\quad
g_s=\operatorname{clip}(1-0.80a,0,1),\quad n_s=0.12a\epsilon.
\]

UNet 输入按 channel 拼接为 `[z0, P_Y(z_s)·g_s, c64·g_s, n_s]`（16 通道）；输出为：

\[
z_E=z_0+a\,\Delta_\theta([z_0,g_sP_Yz_s,g_sc_{64},0.12a\epsilon],Q_{32},y_t,\lambda).
\]

由于 `a=0` 时 `z0=z_s` 且残差被外乘 0，恒有 `z_E=z_s`，与网络残差是否学到零无关。这是结构恒等保证。Q32 和 class/style/time 条件即使在 λ=0 仍会参与网络计算，但输出被外层系数严格屏蔽。

## 3. 架构逐模块与条件通路

实现位于 [`student_models.py`](../../../exp/v28_unified/student_models.py)，基础模块来自 [`ccf_model.py`](../../../exp/v18/ccf_model.py)、[`slf_flow.py`](../../../exp/v20/slf_flow.py)；前两项依赖不表示 E 仍使用 DINO，V32 实际给 E 的是 CNX `Q32`。

| 模块 | 精确结构/维数 | 作用 |
|---|---|---|
| 全局条件 | `raw_stats:417→64`；拼接 one-hot `5`、sinusoidal λ `32`、stats `64` 共 101 维；`Linear(101,192)→SiLU→Linear(192,192)` | 给全网络提供目标类别、编辑强度和类条件纹理统计 |
| sinusoidal λ | 32 维；基频指数项由 10000 控制，输入角频率乘 1000 | 区分编辑强度，而不以单一标量调制深层卷积 |
| 输入 stem | 16 通道（z0、投影亮度、C64、noise 各4），`3×3 Conv→128` | 将源 latent 与受门控结构、弱噪声融合 |
| 64×64 encoder | 2 个 `PureStyleResBlock(128,192)`；每个 GN(16组, affine=False)、FiLM/卷积/SiLU 两次、残差相加 | 学细尺度处理；块只做全局条件调制，不注入 DINO/CNX 的高维空间特征 |
| 32×32 encoder | `3×3 stride-2 Conv 128→192`，2 个 `PureStyleResBlock(192,192)` | 中尺度层级 |
| 下采样 | `3×3 stride-2 Conv 192→288` | 得到 `16×16` bottleneck |
| Q32 投影 | `1×1 Conv 32→96→64`，中间 GN16、SiLU | 把去二阶相关后的空间布局 Q32 变成 bottleneck SPADE 条件 |
| 16×16 bottleneck | `SPADEStyleBlock(288,64,192)` → 8-head `BottleneckAttention(288)` → 第二个 SPADE block | 唯一显式用 Q32 的全局交互瓶颈；保留二维 layout，不直接传入颜色/原图 token |
| 空间路由 | `BottleneckAttention(32,8 heads)→1×1 Conv 32→128`；乘 `tanh(Linear(cond,128))`；bilinear resize 到 32、64 | 用目标类别门控空间 Q32 响应，作为 decoder 中的空间 AdaGN 附加项；路由调制 1×1 Conv 全部零初始化 |
| 32×32 decoder | 最近邻 `repeat_interleave(2)` 上采样、`3×3 Conv 288→192`；与 encoder `h32` 拼接，经 `1×1 384→192` fuse；2 个空间路由残差块 | 受控使用中尺度 skip；skip 注入不等于 P-Core 的高强度生成直连 |
| 64×64 decoder | 最近邻上采样、`3×3 Conv 192→128`；与 `h64` 拼接，经 `1×1 256→128` fuse；2 个空间路由残差块 | 恢复 latent 分辨率并让 Q32 空间路由参与重建 |
| 输出 | GN16(128)→SiLU→`3×3 Conv 128→4`；输出 conv weight/bias 均零初始化 | 预测 latent 残差 `Δθ`；初始输出恰与外层解析起点一致 |

`SPADEStyleBlock` 将空间 Q map 产生的 `(gamma,beta)` 加到归一化 bottleneck features，并把全局 style/time FiLM 用在第二卷积前。`SpatialRoutedResBlock` 的空间 route 项先经 `tanh` 后与全局 FiLM scale/bias 相加；其 route 1×1 conv 零初始化，避免初始时随机空间调制破坏网络优化。全部默认通道：`w0=128,w1=192,w2=288,cond_dim=192`。实际 checkpoint 的 11,131,268 参数是在 `stats_dim=417, arch="unet"` 条件下实数核计，不从注释里的“~11.5M”推算。

## 4. 输入预处理契约：训练、离线评测和部署

### 4.1 `C64` 四通道的真实计算

训练缓存生成在 [`style_bank.py`](../../../exp/v18/style_bank.py)；核心数值变换在 [`structure.py`](../../../src/utils/structure.py)；部署调用 [`pipeline.py`](../../../exp/deploy_v35/pipeline.py) 中同一个 `rgb_to_structure_64`。输入应为 RGB `[0,1]`：

1. ITU-R BT.601 灰度 `Y=.299R+.587G+.114B`。
2. 平均池化 512→128（4×4），反射 padding 的 3×3 binomial Gaussian `(1,2,1;2,4,2;1,2,1)/16`，再平均池化 128→64。
3. 通道 1：`LCN_5`，局部平均残差除以局部 RMS+`.03`，clip `[-3,3]` 后除 3；通道 2：相同过程但 kernel13、epsilon `.04`。
4. 通道 3：Sobel 梯度模长除以每图空间 95 分位数（分位数下限 `.05`），裁剪 `[0,1.5]` 后映射到 `[-1,1]`。
5. 通道 4：四邻域 Laplacian 除以 `3×RMS`（RMS 下限 `.02`），裁剪 `[-1,1]`。

**来源存在需要实测确认的域差异**：V18 的训练 cache 是先从训练 latent 用 S10 解码成图，再从重建 RGB 生成 `c_64`；部署则从用户输入的原始 RGB 直接提取 `c_64`，而 latent 由 A0 encoder 编码。变换函数相同，但输入并非同一 RGB。`V28 phase0_audit.py` 记录其 SD0 VAE 对原缓存 latent 的总体重建 latent MAE `.01541`，不能自动推出 S10 RGB 上的 C64 完全一致。现役 A0 权重 metadata 是艺术数据微调 encoder，并非官方 SD0 encoder，因此这个旧兼容审计也不能证明现役 A0 与训练 latent 一致。上线/复现应使用 `exp.deploy_v35.parity.check_source_preprocessing_parity` 的真实生产路径检查，且在训练侧补一份 source RGB↔S10 重建 C64 差值；不能把当前同函数等同“输入域完全同分布”。

部署 `pipeline._encode_a0` 先将原始 `[0,1]` RGB 映射到 `[-1,1]`，再取 posterior mean×`.18215`。V35 `common.measure_e2e_speed_and_params` 的旧 profiler 却直接调用 `encode(rgb01)` 且临时构造不同 C64 拼接；不能据这个测速 helper 推断训练契约。后者需要在系统章单列审计，不能悄悄替换成“同一个正式 E 输入”。

### 4.2 `Q32` 的拟合、投影与 Stiefel 约束

冻结 ImageNet ConvNeXt-Tiny，截取 `features[:6]`，Stage-3 输出 `384×16×16`。灰度图变三通道、bilinear 到 256²、ImageNet mean/std 归一化。逐图在空间维做零均值/单位 std 标准化，每 token 通道向量再单位 L2 化并乘 `sqrt(384)`，末尾再中心化。利用仅 train_4400 的 CNX 特征拟合 `W_stiefel∈R^{384×32}` 的前 32 个右奇异向量；将每图投影特征中心化后做 float32 compact SVD，计算 `Q=U Vh×16`，reshape 为 `32×16×16`。因此对于满行秩且中心化条件满足的矩阵，`QQᵀ/256≈I`。

V32 实测未投影 CNX Stage-3 的 5 类 Gram probe 为 `91.33%`；Stiefel Q32 降至 `20.67%`（5 类随机水平 20%），holdout 上 Gram identity 最大误差 `1.9503e-4`。这是二阶 Gram 统计的消泄漏结果，**不是** Q32 对类别/风格完全不可预测：论文自己报告空间布局 probe `76.33%`。

**论文/实现小差异需修订或脚注**：`paper.tex` 描述极分解时使用 `δ=1e-6` 奇异值下限处理近奇异输入；现有 `stiefel_polar_quotient` 实际调用 `torch.linalg.svd` 后直接用 `U @ Vh`，不读取 singular values，也未显式 clamp `δ`。缺陷类平坦输入的稳定性应作为待核实数值行为，不能声称该 floor 在当前实现被执行。

### 4.3 `raw_stats: 5×417` 如何生成

V32 `build_cnx_assets.py` 在 S10 解码的 train split 逐图提取：27-D Oklab (`mean3 + std3 + covariance6 + quantile15`)、6-D Haar log-energy signature、384-D RGB ConvNeXt Stage-3 空间均值，拼成 417-D。**E 的类统计**从每类用独立 generator `seed=SEED_V32+100=20261232` 不放回随机抽 64 张；对选中 `[5,64,417]` 用这320张 flatten 的全局 mean/std 标准化（std floor `.01`）后，沿样本轴取每类均值，得到5×417。另一个使用全部4,400张 mean/std 标准化的 `norm_417` 属于 P 端 K8/instance style bank，不应误当成 E raw_stats 的独立预处理步骤。类条件映射由 `Linear(417,64)` 学得；417-D 不是417个额外可训练/预计算画家实例 token。

Haar 6-D 的现有实现来自 [`train_prism1plus.haar_signature`](../../../exp/v27_single/train_prism1plus.py)：灰度图做两级 DWT，第一层3个高频band和第二层3个高频band，共6个；以第二级LL空间方差（floor `1e-5`）作归一化，对能量比加 `1e-5` 后取log。论文的“3-level Haar 6-D”措辞与这个两级、每级3频带的实际实现不一致，精确复现应按代码。

`P_Y/P_C/mu_c/std_c` 则取自加载的 V19 foundation latent priors，随 E checkpoint 一起保存；E 当前做色度起点调整用 `apply_latent_chroma_shift(alpha=1.0)`，再乘 `.35λ` 混入起点。这些先验以 latent 空间/类划分定义，不能和 417-D Oklab 统计混为一谈。P 端 A3 的亮度低频 `u_y/mu_low_1d/std_low_1d` 是另从训练数据生成并由 V34 保存，不在 E 本身输出里。

## 5. 数据、训练目标与 teacher lineage

### 5.1 训练样本池构成

E trainer 从 V18 `ccf_pool_cache.pt` 读取 4,400 张平衡训练图，每个 5 画派各 880 张；来源经过去重，并排除 test750 与指定参考 stem。每张有 scaled latent `z`、类别 `sid`、预处理结构 `c_64`；V32 CNX cache 给同源图对应的 `Q32`。trainer 载入 V28 的 7,500 行 `pool_V22_clean.pt`，按 `src` 索引到 4,400 训练 latent，再取监督目标和目标类：

- Phase 4.5 pool 先对每类选择 300 个训练 source，共 1,500 个源作品；每图和 5 个目标类配对，共 7,500 个训练对（Cross 6,000、Same 1,500）。
- `same` 目标行保持 `hiC/hiS = source latent`；训练时无论强度怎样都显式 `torch.where(same, source, tgt)`，把它变为恒等监督。
- Cross 行由唯一 teacher 对每源/目标画派产生 `hiC` 与 `hiS` 两个 latent 端点，终点数据按 `fp16` 缓存在 teacher pool；模型训练时在线在两个端点间插值，不重跑 teacher。
- Cross 每步重采样（有放回）源/目标行；不是每步看 96 个新 source，也不能把 2,800×96 当成 268,800 个不同作品。

### 5.2 V22 teacher：单一/一致监督的来历与残余 DINO

pool 的构造入口 [`phase3_4_5.py`](../../../exp/v28_unified/phase3_4_5.py) 和 teacher [`teacher_routes.py`](../../../exp/v28_unified/teacher_routes.py)：

1. `task_plan(train)` 每个 source 类种子抽 300 张。每源广播五个 `tid`；cross row 由 `V22CleanTeacher.generate_two_tiers` 产生 hiC/hiS；same row 初始为原 source latent。
2. teacher 建立 P1 anchor：V22 teacher 的 basis/latent style fiber 来源 V19/V21；anchor 还通过 V6 B4、canonicalizer 和冻结的 P1 SpatiallyRoutedChordNet。随后 V22 Peak1500 `PrismCore` 从同一 anchor 对相同 noise 生成高内容和高风格两个终点。
3. hiC 固定 gate `g=.50`，solver参数以 `D5_SOLVER` 为底，覆盖 `tau_min=.38,tau_hi=.74,steps=6,ws_fig=3.8,wc_fig=1.80,wc_abs=1.50`；hiS用 `g=.42`，覆盖 `tau_min=.28,tau_hi=.55,steps=6,wc_fig=wc_abs=1.0`。两者完整CFG，`rescale_phi=.48`。两档完整常数如下，不把这个旧教师solver抄到现役P的DPM-2M调度。
4. **可追溯到 DINO**：teacher 调用 `integrate_flow(ep, anc, y, d16, ...)`，其中 `d16=tr["dino_16"]`；P1/fiber 构造也依赖历史 StyleFiber/VGG/DINO 描述。`pool_V22_clean.pt` 构建默认用了 `V21` cache。不能仅因 V32 重提了学生 Q32 和 417-D 统计而认定监督 pool 已重新生成成 CNX-only。

当前可用的证据足以说明 DINO 出现在监督生成链，但不足以将 teacher 运行时所有权重/统计来源逐个重建到位：对应本地 pool 不存在，V19 foundation cache 与 raw teacher ckpt 当前也缺失；继续往前的每个冻结产物应由远端原始 manifest/hash 复核。不要把论文内“全链路 Zero-DINO”广义措辞延伸到本 E 的 teacher 祖先。

| V22单教师生成参数 | hiC | hiS |
|---|---:|---:|
| fixed gate g | .50 | .42 |
| tau_min / tau_hi | .38 / .74 | .28 / .55 |
| 实际tau0=`tau_min+(tau_hi-tau_min)*g` | .5600 | .3934 |
| steps / solver | 6 / midpoint RK2 | 6 / midpoint RK2 |
| ws_fig | 3.8 | 4.2（继承D5） |
| wc_fig / wc_abs | 1.80 / 1.50 | 1.00 / 1.00 |
| wsp_fig_late / wsp_abs | 2.4 / 5.2 | 2.4 / 5.2 |
| lscale_abs / 实际lscale | .34 / .6700 | .34 / .6172 |
| style mode / CFG | 默认`core8` / full | 默认`core8` / full |
| rescale_phi | .48 | .48 |

旧教师条件先按 `c8_w=clip(1-g,0,.85)` 将16²布局与2×池化/上采样的8²代理混合；style向量来自旧core K8 bank。令 `gl=clip((progress-.36)/.32,0,1)`，`wc=g*(wc_fig-.45gl)+(1-g)*wc_abs`，`ws_j=g*(ws_fig-1.1gl)+(1-g)*1.4`，`ws_p=g*gl*wsp_fig_late+(1-g)*wsp_abs`。rescale参考 `g*v_sc+(1-g)*v_s0` 的std；同一source/target的hiC/hiS共用P1 anchor及epsilon。P1 anchor先 `canon(c1_gentle,augment=False)`→B4→色度shift alpha=.20，再加P1预测残差，chord为目标barycenter减源fiber编码。teacher batch默认32，输出FP16 CPU；6步midpoint RK2是12次四分支速度评估，不能与现役6步DPM-2M的7次四分支混算。公式入口 [`core.py`](../../../exp/v22/core.py) 与 [`teacher_routes.py`](../../../exp/v28_unified/teacher_routes.py)。

### 5.3 连续 2-tier 目标插值与强度分布

`eff_batch=96` 用累计整数配额实现20% identity / 80% cross：`n_same=floor(step*96/5)-floor((step-1)*96/5)`，每5步为19/19/19/19/20个same，其余cross。因此每步不是精确19.2张，5步与2800步总计才精确20%；2800步为53,760次same、215,040次cross曝光。cross的10位置pattern是 `[0,0,0,1,1,1,2,2,3,3]`，按跨步累计cross索引分配后随机排列：

| Cross pattern | 份额（占 Cross） | 强度 λ | 目标 |
|---|---:|---|---|
| mode 0 | 30% | 固定 `0.45` | 完整高内容 `hiC` |
| mode 1 | 30% | 固定 `1.00` | 完整高风格 `hiS` |
| mode 2 | 20% | `0.05 + 0.40U`, `U~Uniform[0,1)` | source→hiC 线性插值，系数 `clip(λ/.45,0,1)` |
| mode 3 | 20% | `0.45 + 0.55U` | hiC→hiS 线性插值，系数 `clip((λ-.45)/.55,0,1)` |
| Same identity | 占全 batch 20% | `Uniform[0,1)` | 目标恒为 source，独立抽目标类与 source 类相同 |

上述比例在训练总 batch 的 cross 子集下对应 24% hiC 锚、24% hiS 锚、16% 低区间连续插值、16% 高区间连续插值，另 20% same 恒等。`_sample_duel_batch` 确保每 step 前 4 个 pixel 子样本来自 cross task。没有离散第三档中间教师，因此避免老 `3tier` 在 λ≈`.60` 缺训练监督而塌回恒等的空洞。不要把“两个终点”误解成 λ 只取 `.45/1.0`；80% cross 中有连续中间强度样本。

## 6. 全部训练损失：逐项公式、触发和总权重

所有模型/目标 latent tensor 保持 float32 路径；可学习 E 只从随机权重初始化；S10 decoder、VGG-16 与 ConvNeXt perceptual/discriminator feature trunks 冻结。S10-BF16 路径只为像素端梯度 bridge 计算 RGB 和感知梯度，不更新 decoder。

### 6.1 主 latent 端点回归

单样本均值 Smooth-L1：

\[
L_{Huber,i}=\operatorname{mean}_{c,h,w}\operatorname{SmoothL1}_{\beta=0.06}(z_{E,i}-z^*_i).
\]

Cross 的强度相关权重为

\[
w_{L1}(\lambda)=0.14+0.86\,\operatorname{clip}((0.75-\lambda)/0.35,0,1),
\]

所以 λ≤`.40` 权重 1.0、`.40→.75` 平滑降到 `.14`、λ≥`.75` 保持 `.14`；Same 恒取 `1.0`。这让强编辑区可由感知目标恢复纹理，而不让 latent L1 平均化独占梯度。每 microbatch 对 `L_Huber×w` 取 mean，乘 `micro/eff_batch=1/3` 做梯度累加。

### 6.2 Haar 高频保留

对预测与目标做一级正交 2D Haar；只约束高频 LH、HL、HH，不把 LL 作为额外 band loss：

\[
L_{Haar}=1.0\|LH_p-LH_t\|_1+1.0\|HL_p-HL_t\|_1+0.5\|HH_p-HH_t\|_1,\quad
L_{latent}=\operatorname{mean}_i(w_{L1,i}L_{Huber,i})+0.20L_{Haar}.
\]

Haar 子项当前在 microbatch 上以标量全元素 mean 实现；是频带绝对匹配，不能解读成“只保留高频能量比”。

### 6.3 冻结 S10 的像素/感知/结构 bridge

每次更新仅用 `pixel_micro=4` 个 cross 样本，S10 解码预测 `pred` 与 `target`、`source` latent；decoder 用 S10 checkpoint 自带 PQC，一次并由 `decode_s10` 处理缩放。标量：

\[
L_{pix}=\operatorname{mean}_i\{w_{style,i}L_{style,i}+\mathbf{1}_{cross,\lambda>.15}(1.6L_{GSS,i}+1.8L_{LCN,i})\},\quad
L_{G,i}=L_{latent}+0.38L_{pix}+w_{adv}(step)L_{adv}.
\]

细分如下：

| 子项 | 当前代码实现 | 权重 / 门控 |
|---|---|---|
| 多层统计 moment | 冻结无归一化 VGG-16 特征：含27-D Oklab×3、VGG s1/s2/s3/s4 的通道mean/std，以及s2/s3/s4由48-D固定正交投影形成的低秩Gram上三角（signed square-root）；对 `(f_pred-f_tgt)/scale` 做 Smooth-L1，β=.20，逐维/样本均值；scale 在训练前由 hiS cross pool 固定48个latent估计，std floor `.03` | `L_style=.25 L_moment + .22 L_VGG-SWD + .28 L_CNX-SWD` 内 `.25`；没有在线估计该项梯度范数 |
| VGG Patch-SWD | S10 输出 VGG s1/s2/s3 features 自适应池至 16×16 tokens；每层用独立 `64` 维随机正交切片（实际按每 step 的 QR 采样），每切片投影排序后计算一维距离；三层求均值 | `L_style` 中 `.22` |
| ConvNeXt/RGB Patch-SWD | 冻结 ConvNeXt-Tiny stage tokens；rgb 3×3 patch tokens stride4 再每4采样，1024 tokens；CNX s1 stride4 降为1024 tokens，s2 1024 tokens，s3 256 tokens。内部 SWD=`1.1 RGB + .35 s1 + .45 s2 + .55 s3` | `L_style` 中 `.28`；与 VGG SWD 不同，内部各尺度不是相同权重 |
| 风格样本加权 | pixel 4 样本中 λ>.60 的权重 `1.8`，否则 `1.0`；作用在整个 `style_ps`（moment+VGG-SWD+CNX-SWD），不作用 GSS/LCN | 仅 `L_style` 有样本权重；之后 batch mean |
| 灰度 Gram 自相似 GSS | 冻结 VGG relu4_2 灰度特征，池到 16×16，沿通道单位归一化，比较预测与 source 空间 Gram，Smooth-L1 β=.05 | `1.6×GSS`，只对 cross 且 λ>.15 启用 |
| latent LCN | 用训练拟合 `w_luma,b_luma` 从 pred/source latent 线性投影出亮度，clamp `[0,1]`，kernel5/eps.03 LCN；逐像素平方差均值 | `1.8×LCN`，同样只对 cross 且 λ>.15 启用 |
| pixel 与训练总损失 | 每次只取 batch 的前4 cross 样本；pixel scalar 不乘 `4/96`，它作为独立 pixel microbatch 平均 loss 加入被选择样本的 generator 梯度 | `0.38×L_pix`；后续 latent-only 92 个样本以 `1/3` 权重累计 |

VGG 与 CNX 的 SWD projection 在每训练 step 由 float32 Gaussian 矩阵分别 QR 产生：通道数为 `(64,128,256)`，64 维 Q frame；seed 为 `SEED_V32+7000+step`。这意味着有限样本方向会跨 step 变化且由逐步 seed 固定；projection 并非 checkpoint 中持久参数。

### 6.4 Projected GAN 的启用节奏与 D/G 更新

判别器是 6 个 spectral-normalized projection heads：VGG s2/s3/s4 和 CNX s1/s2/s3 各自随机正交投影到 64 通道，再用两层卷积（宽96、LeakyReLU .2）、real/fake head 和 5 类 projection embedding。特征 trunk 冻结；六个头的可训练参数从随机初始化开始。判别器不得称作预训练风格裁判，也不与 E 共享参数。

对 pixel microbatch 的 cross 样本，style-specific hinge ramp 为：

\[
r_i=\operatorname{clip}((\lambda_i-.35)/.40,0,1),\qquad
L_{adv}=-\operatorname{mean}_i(r_iD(fake_i,t_i)),
\]

\[
w_{adv}(step)=.05\operatorname{clip}((step-350)/300,0,1).
\]

E 的 adversarial generator 梯度 step≤350 为零，351 开始小于最终权重，step650 达到 `.05`。这个**只描述 G 的 adversarial loss 系数**：D 本身在 `step=1...` 每步都尝试对缓存的 pixel batch 做 hinge 更新，只要 batch ramp 总和大于零（很多步会有跨画派 λ>.35 样本）。D loss 是 `mean[r*(ReLU(1-D(real))+ReLU(1+D(fake)))]`。代码中每一步先更新 G，再用同一 pixel microbatch 中 detach 的真实/生成图像更新 D；若四个样本 ramp 全零，则跳过 D optimizer step。Generator 计算 adv 时暂时冻结 D 参数，但保留对生成图输入的梯度。

单个 E 的质量提升不能只归功于 GAN：感知 bridge、结构项、λ 大于 .6 的风格加权、latent L1 松弛、teacher端点和 D 同时发挥作用；当前 V32 训练记录没有 E 的同样权重“关 GAN/关像素损失”正交消融。

## 7. 2800 步执行参数、随机数、调度与 checkpoint

| 项 | 代码默认/实际值 | 可复现解释 |
|---|---|---|
| 入口 | `python -m exp.v32_nodino.train_ecore_nodino --device cuda` | CLI `--updates` 缺省 2800；`--smoke` 是 6 updates，不是正式质量训练 |
| 权重初始化 | `build_student_model("unet", 417)` 新建；不载入旧 E 权重 | E student 独立重训；D 也新建 |
| 更新数 | 2800 | 当前 EMA checkpoint 确认 `step=2800` |
| generator optimizer | AdamW；peak LR `4.5e-4`；β=(.5,.99)；weight decay `1.5e-4` | G 全部模型参数一个 param group |
| discriminator optimizer | AdamW；peak LR `2.0e-4`；β=(.5,.99)；weight decay `1.0e-4` | D 所有 heads 一组 |
| LR scheduler | 两 optimizer 共用倍率：1–150 线性 warmup `step/150`；之后 `0.08 + 0.92×.5×(1+cos(π×(step−150)/(2800−150)))` | 末 step LR 是峰值的 8%，G 约 `3.6e-5`、D 约 `1.6e-5` |
| 梯度 clip | G norm `1.5,error_if_nonfinite=True`；D只传norm `2.0`，非有限报错选项沿用默认false | 非有限G梯度崩溃退出；不能声称D有同样报错保护 |
| effective batch | 96 | `micro=32`，串行3个microbatch 梯度累积；不是 DataLoader 自动 batch |
| pixel microbatch | 4 | 每 step 对4个 cross 样本算 S10/VGG/CNX/GSS/LCN；其余样本仅 latent loss |
| EMA | 每 optimizer update `ema.lerp_(online,.006)` | 初始化时 EMA=随机在线模型；实际 beta `.994` |
| 数值执行 | TF32 cudnn & matmul 开启，`cudnn.benchmark=True`；未见 E 训练 autocast | 主 latent/model 路径 `.float()`；PixelBridge 的 decoder 和特征前向使用 BF16 bridge |
| 全局 seed | `SEED_V32+10 = 20261142` | 初始化 `seed_all` Python/NumPy/Torch/CUDA |
| pool sampler generator | `SEED_V32+33 = 20261165` | 用于 source/target row、强度 pattern、随机顺序 |
| D 固定投影 | `SEED_V32+303 = 20261435` | 只显式控制六路固定随机正交投影；heads 的普通卷积/embedding初始化消费当时全局Torch RNG |
| SWD slice projection | 每 step seed `SEED_V32+7000+step = 20268132+step` | QR 维度 `(64,128,256)`，每步新投影 |
| 模型 `noise` | `torch.randn_like(zs)` | 受全局 RNG 驱动；E 只用 `.12λ` 注入，不固定重放 |
| 日志 | step1、每400步、终步 | 输出 lat/pix/adv/D/grad norm、吞吐；训练脚本没有写逐步结构化 JSONL |
| 正式 checkpoint | 训练完成原子保存 `ema,raw_stats,priors,step,params,arch,nodino` | 不保存 optimizer / online / disc / RNG / sampler state / source `git SHA` |
| 中断恢复 | checkpoint存在而 report 缺失时，只加载 EMA 再做评测 | **不能从该 checkpoint 继续训练**；现有训练循环也没有周期 resume 包 |

**可重复性上的隐藏依赖**：入口在构造 assets 前调用 `seed_all(SEED_V32+10)`；若 V32 caches 已齐全，asset函数直接返回，不重置 RNG；若缓存缺失需要生成，`build_or_load_cnx_assets` 内会再次 `seed_all(SEED_V32)` 并执行额外随机模型/探针过程。模型初始化还排在冻结feature trunks、D等对象构造之后。因此仅抄下入口 seed 不足以保证精确重播；必须记录“assets是构建还是命中”并显式保存构建完成后的全局RNG。普通 cuDNN TF32/benchmark 也未保证跨GPU逐位确定。

实际权重的基本 load 核验（CPU 可执行，不启动训练/GPU）：

```powershell
python -c "import torch; p='runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt'; c=torch.load(p,map_location='cpu',weights_only=False); print(c['step'],c['params'],c['arch'],c['nodino'],c['raw_stats'].shape,sorted(c['priors']))"
```

应得到 `2800 11131268 unet True torch.Size([5, 417]) ['P_C','P_Y','mu_c','std_c']`。官方 checkpoint SHA256 用 `Get-FileHash ... -Algorithm SHA256` 核验。权重加载不能证明训练 cache、teacher pool 和特征权重已齐全。

## 8. 历史审计快照：本机当时可确认项与缺口

| 项目 | 可确认来源 | 结果与限制 |
|---|---|---|
| EMA 权重 | 本地 `.pt` + `runs/v32_nodino/v32_nodino_summary.json` + SHA | 权重可加载，11,131,268 参数、step2800、EMA、stats/priors 均存在 |
| E 模型 full test750 | [`NODINO_REPORT.md`](../../archive/README.md) / V32 JSON | 表中是 Cross600 主指标，Same150 单列；见第9节 |
| E 独立时长/VRAM | 报告没有单独记录 | 无可信值。`v32_nodino_summary` 中 `27.14min/16.191GB` 属于 **22.29M P-Core** 训练，不能套给 E |
| Pool V22 | 代码要求 `runs/v28_unified/pools/pool_V22_clean.pt` | 当前本地缺失；缺它即无法复训 |
| V18 source cache | `runs/v18/cache/ccf_pool_cache.pt` | 当前本地缺失；其中含训练 latent/C64/luma projection；test750结构缓存另行存在，不可代替训练cache |
| V19 priors | `runs/v19/cache/v19_foundation.pt` | 当前本地缺失；trainer 和 loader 需要 latent priors |
| V32 Q32 与 class stats | `runs/v32_nodino/cache/{cnx_stiefel_cache,k8_cnx417_bank,ecore_raw_stats_cnx417}.pt` | 当前本地存在，但建立依赖上游 V18 cache 和 ConvNeXt 文件 |
| 原伪 GT / teacher assets | `pseudo_gt_24h/orig_mean_fp16`、V22/V19/V21 老模型和缓存 | 本地状态不齐；创建池的入口会从这些路径生成/装配 |
| optimizer/RNG resume | E final checkpoint 内不存在 | 无法精确从任意中断步续训；重跑需重新随机初始化训练 |

因此目前可做权重/推理代码审计，但不能声称“在当前 G:\WEAVE checkout 可从原始数据完整训练复现”。按 [V32 报告](../../archive/README.md)，4090 的 P-Core 训练实测为 27.14 分钟、峰值 16.191GB；这是另一个网络的环境参考，不是 E 的容量基准。

## 9. V28→V32 选择证据：历史 E 的选择依据

V28 历史实验回答了“单步学生如何学成一致映射”；V32 由从头训练的 E 用新 CNX Q32 重新拟合选定监督池。下表保留原始 protocol 标签与样本数，避免把候选筛选、300 样本教师审计、750任务测试和 V35 因果消融混成一种证据。

### 9.1 V28 的目标一致性与 2-tier 决策

| 历史臂/实验 | 报告读数 | 支持的决定 / 限制 |
|---|---|---|
| 多专家 Pool A → 单步 U-Net `M2`，2-tier/calibrated | λ=1.00：`40.17% Top-1 / C=.766 / S=.438` | 离线逐图挑冠军不保证批量学生可学；teacher 输出映射异构 |
| Pool B，独立优化器的单样本优化终点 | λ=.40/.75/1.00/1.15：`3.67/8.00/14.67/19.67% Top-1` | 多样的逐图数值优化终点没有公共函数一致性；不选作 student GT |
| Pool A/B/C 等混合与 3-tier | `l060` 常落到 `~0.83–1.17%` identity-like | 离散 `{.40,.75,1}` cross anchors 与 same 强度随机覆盖之间造成监督空洞；3-tier 被否决 |
| Phase 4.5 单一 V22 Peak1500 teacher、干净连续 2-tier、2800步 | `l040/l060/l075/l100/l115` Top-1 `40.50/49.83/53.50/58.67/60.00%`；λ=1 C `.594`、S `.477`；wrong `1.50%`、Same `98.0%` | 同一教师产生两个有序端点、全区间连续插值，无中强度死区；被选为 V28 后续底座 |
| Phase 4.5 Pool V22 300项教师池抽审（**N=300**） | hiC Top-1 `68.00%`；hiS `87.67%`；hiS ER `81.67%`, Uki `75.00%`, DINO-S `.5878` | 支持两端点质量充分；不是 7,500 训练对的独立质量结论，也不能当成 E 学生指标 |
| Final_5k seed0 / seed1 V28 学生 | λ=1 Top-1 `58.67/58.50%`；DINO-S `.479/.482`；两 seed 差 Top-1 `+0.17pp`，CI `[-2.00,+2.33]pp` | 两个旧配置 seed 有重现性证据；并不等于后来的 V32 Zero-DINO E 做了双种子 |
| V28 Adv1NFE `Projected GAN` vs Final_5k seed0 | 1-NFE λ=1 Top-1 `66.83%` vs `58.67%`（+8.17pp，CI `[5.50,10.83]`）；DINO-S `.5079` vs `.4792`；LPIPS `.5833` vs `.6146`；wrong `.83%` | 提供单步高强度回归应松开 L1、加 pixel/结构/adv 项的配方先例；Adv1NFE 是以 Final_5k seed0 热启动的**另一个模型**，不是 V32 E checkpoint，也不是 V32 相同初始化/条件对照 |

详表见 [`V28 PROGRESS`](../../archive/README.md) 第四至八节。文档里 Phase4.5 的 pool=7,500 对和单独审计 N=300 是不同单位，不能写作同一 N。

### 9.2 V32 的学生替换与测量

V32 清除学生端 DINO 表征：Frozen CNX Tiny Stage-3（12.348M 特征网络参数，不计入 E trainable 参数）、CNX Stiefel Q32、417-D Zero-DINO class stats 与 K8 scene/style bank；E 从随机权重初始化，2800 updates，目标仍为 V22 clean pool。其 Cross600 结果由 [`NODINO_REPORT.md`](../../archive/README.md) 汇总：

| `ECore_NoDINO` λ | DINO-C↑ | DINO-S↑ | CSD Top-1↑ | LPIPS↓ | Same150 Top-1 | 说明 |
|---:|---:|---:|---:|---:|---:|---|
| `.40` | `.8560` | `.4077` | `20.17%` | `.3503` | `98.7%` | 高保内容、风格编辑有限 |
| `.60` | `.7781` | `.4407` | `38.83%` | `.4322` | `98.7%` | 平滑过渡，无 λ=.60 恒等洞 |
| `.75` | `.7204` | `.4671` | `45.17%` | `.4734` | `98.0%` | 官方 V32 round 为45.17；V35 P7 报45.33，保留各自来源 |
| `1.00` | `.5674` | `.5077` | `67.17%` | `.5959` | `98.0%` | 高风格 E-only，仍只有单步质量上限 |
| `1.00 wrong target` | `.5677` | `.4307` | `1.17%` | `.5959` | `98.0%` | 强目标因果响应；wrong 控制不能替代多随机种子 |

后来 V35 `P7_Eonly` 使用锁定 final 系统/批评测也报告 λ=1 `C=.5675,S=.5077,Top-1=66.83%`，Same150 `98.67%`；λ=.75 `C=.7204,S=.4671,Top-1=45.33%`。与 V32 差值很小但不完全同一报告口径。V35 用同一 P 固定权重进行草稿因果测试，在 s=1.00：

| P 的起点 | C | S | Top-1 | Source lock (`pred_eq_src`) |
|---|---:|---:|---:|---:|
| 原 source latent | `.7848` | `.4646` | `10.17%` | `74.67%` |
| 色度匹配 source | `.7555` | `.4696` | `17.17%` | `65.50%` |
| E draft | `.5522` | `.5485` | `66.17%` | `24.17%` |
| E draft + A3 | `.5628` | `.5570` | `69.00%` | `20.33%` |

这个 2×2/同 P 因果链说明 E draft 把 P 从“同源回拷 basin”路由到目标区域；它不是在等内容下纯提升 P 指标，因为换 draft 同时改变 P 的起始内容工作点。完整臂与 CI 在 [`p1_ecore_report.json`](../../archive/README.md)，E-only 全曲线在 [`p7_biglittle_report.json`](../../archive/README.md)。E 不是全谱替身：V35 E-only λ=1 的逐目标 Top-1 为 ER `57.50%`、Imp `95.83%`、Min `96.67%`、Roc `68.33%`、Uki `15.83%`；Uki/ER短板正是继续依靠 P 强重绘，而非无限扩大单步 E 的理由。

注意，V32报表里 `s100 vs V29` 以及 V28/V32 中若干对测试集指标做 checkpoint/候选比较，都意味着 test750 已参与闭集研发选择；它是冻结协议的主要正式测量集，不应再被称作完全未接触的 holdout。作品级 Holdout、Artist-Holdout 的严格独立结论另行报告。

## 10. 历史 V35 推理协同：E 张量相同，调用点不同

正式高内容出口：生产调用 `run_e_only(rgb, tid, λ, eps, use_a3=False)`，E 输出后 S10B decode，不加载 P；V35系统按 `E` 主线定位高内容 `λ≤.75`。强风格重绘：`run_e_to_p` 根据 `make_v35_schedule(s)` 设定 E 的 `draft_lambda`、从 CNX scene key 匹配目标 K8、得到 E draft，再在 E 外部执行 A3，并调用 P。V35 s=.85 的 locked schedule 用 E λ=.75；s=1.00 用 E λ=.90。**评测 E-only λ、P knob s 和 E draft λ 是三个可不同的量**，不要抄成一个 strength 参数。

训练时 `noise=torch.randn_like(zs)`，生产 pipeline 则由 caller 传入 `eps`。部署评测/测速一般使用由 task ID hash 派生的 deterministic epsilon（[`parity.py`](../../../exp/deploy_v35/parity.py)），在线应用应自行固定或抽取 RNG；不传 `eps` 给部署公开 API 会是调用错误。两端 E noise shape/dtype 应 `B×4×64×64,float32`，只经网络 `.12λ` 通道注入；P 的 `z_tau0=(1−tau0)eps+tau0 z_A3` 才是生成轨迹初态，概念不能混同。

模型报告把 E 标为1-NFE，是一次E forward。高内容 RGB→RGB 完整pipeline还包含A0 encode、结构/CNX提取、S10 decode；计时须看完整系统入口。4090老报告将 V32 E `41.68ms b1 / 30.20ms/img b16` 标签为“冷启动”，但对应重复循环/预热不证明包含进程启动和权重加载；本报告把它保留为2026-11-25的**历史已加载RGB→RGB计时**。论文当前表列的warm速度是另一测量/运行配置，应以 [`paper.tex`](../../../icme2027/paper.tex) 和同轮 deployment JSON 为准，不把模型裸forward、host E2E与process cold混报。

## 11. 历史研究未探索/未证明的 E 结论

以下项目不是本权重已做完的 sweep；列出它们是为了避免交专家时误读旧 P / Reference E 结果：

| 未证实点 | 当前证据边界 |
|---|---|
| E 随机种子重现方差 | 找到一个 V32 E 权重/seed `20261142`；V28 两个旧配置种子不等于同架构、同 pool、同条件的 V32 双种子复现 |
| 2800 是否全局最优 | 只保存最后 2800 EMA。未见 E 在同初始状态下 1800/3500/4500 EMA checkpoints 的受控曲线；P5 P-Core 时长 bell-curve 不能外推 E |
| E LR/β/WD 优势 | 现役 E 是一组 G/D AdamW 参数；没有 E 专属学习率、多组 decay、Adam beta/EMA 或 Muon 对照 |
| GAN 的独立净增益 | V32 E 没有同条件无 GAN 对照；V28 Adv1NFE 比旧底座好，但它热启动、条件与训练阶段都不同 |
| 感知 loss 与各权重的贡献 | `.38 pixel`、moment/VGG/CNX/GSS/LCN 子项均是一起执行；没有当前 E 的逐项消融或完整梯度范数时间序列 |
| 噪声用途 | 没有系统对比 `noise=None/zero/不同方差/固定噪声` 对训练及部署质量的影响；论文/管线中 noise 的来源和 seed 管理不等于模型噪声鲁棒性已验证 |
| teacher 目标误差/偏置 | 没有对完整 7,500 pair 做现代 CNX 评测、DINO-free teacher 再生成或对 teacher source diversity 做当前 E 配对消融 |
| C64 训练/部署域差异 | 函数共用且有 pipeline parity 工具；未找到被报告的完整训练缓存 S10 RGB 与原始部署 RGB 的逐图 C64 误差分布 |
| style stats 变体 | 没有独立测试 417D 中 Oklab/Haar/CNX 分量、64 exemplar 抽样、K8 与 E 类统计是否必要 |
| 特征替代 | 当前证据支持学生端以CNX替代DINO构造Q32；旧V22 teacher targets没有因此重生成，不证明所有冻结CNN、预训练域或投影维数一样好 |
| 更强单步视觉目标 | V28 有 adversarial+pixel 的组合先例，但当前 E 的不同 teacher、不同 Q32、DINO-free student 协议未进行统一对照 |
| 全量复现实验 | 当前本地缺 teacher pool、V18/V19 cache 与若干先验输入；checkpoint 是部署资产，不是完整可重训 bundle |

特别注意 E λ=1 仅将 DINO-S 推到 `.508` 左右、Ukiyo-e 只有约 16% Top-1。不能用提高单步强度这一句话推断能解决该弱项；高强度跨风格纹理合成在系统里由 P-Core承担。

## 12. 归档的专家调参建议

> 本节保留原评审建议以说明历史研究边界；本轮收束不继续该实验队列。当前执行目标见[最终配方](../../training/V35_PRODUCTION.md)和[资产重建登记](../../training/ASSETS_AND_REBUILD.md)。

以下均为**未来待验证实验计划，不是现有实测结论**。每轮先补齐恢复资产和预注册独立指标，再训练；不直接消耗闭集 test750 做超参选择。

1. **先锁定复现基线而不是立即改模型**：保存本地/远端的 checkpoint SHA、训练脚本 Git SHA、ConvNeXt weight hash、`pool_V22_clean.pt` hash 与 teacher manifest、V18 split manifest、seed、旧 `raw_stats`/priors、环境版本；从独立节点恢复 optimizer/RNG 的只能算新 run，不声称 exact continuation。
2. **先评估源图预处理契约**：在固定同一批 train source 上分别算 S10-reconstructed RGB 与 production raw RGB 的 `C64`、CNX grayscale 输入、Q32 差值。若存在明显分布偏移，再做单变量 C64/input-domain 修复；不得同时改 latent encoder、teacher endpoints 和结构定义。
3. **最高科学价值的 teacher-source 对照**：固定学生初始化 seed、所有 optimizer/loss/batch/step，只替换现有 V22（含 DINO ancestor）伪标签与严格 DINO-free teacher/source 生成的匹配 endpoint；保持每个 source/target pair 与 noise 对齐。重点看 student 的 Cross600/独立 Work-Disjoint 指标、错目标、Same150 和不同类别；这能回答目标池表征祖先是否影响当前“Zero-DINO E”。
4. **在目标/输入契约确认后，做最小 E 优化对照**：固定数据、结构、loss，只比较baseline和一个LR候选；根据已记录梯度/更新范数，从`.75×`或`1.25×`中选一边，先同初始化/共同seed做500–1000步坏趋势筛除。通过才做完整2800步、第二共同seed及独立Work-Holdout；之后才单测EMA或时长。当前函数没有LR命令行参数，需配置化并写入metadata。这里不预言LR方向一定有益。
5. **GAN/loss 拆分延后**：先记录各 loss 对同一参数集合的梯度范数与夹角，再比较现有 `.05` 对抗渐入 vs 关闭 adversarial；只在显示对抗主导或过弱时再扫最终权重/启动步。随后才分别测 `.38` pixel scale 或特定结构项，不同时改 GAN ramp、pixel scale、L1 min-weight，否则无法解释原因。
6. **按错误类型选择指标**：内容损坏看 DINO-C / 灰度结构 / LPIPS 与 Same150；目标错控看 true-vs-wrong target gap；风格偏弱看 DINO-S Top-1 及 ER/Uki 子类，不能只看全局 mean；生成器更“像 teacher”不自动代表达到更好的外部前沿。
7. **选择和汇报分集**：训练侧 calibration 只负责选候选；最终一轮完整 `test750` 按 Cross600、Same150 独立汇报，独立 Work-Disjoint/Artist-Holdout 作外推验证；记录 task count、有效 source clusters、seed、decode protocol、S10 hash、CI。test750 已有历史选择痕迹，不能用它再反复挑新 loss 权重。

单独扩 E 容量、把 λ1 的低风格分数作为唯一目标、只延长 steps、换 Muon、或提高 D 强度都不是当前证据支持的第一动作。若专家预算只能做一个主问题，优先做监督血缘/输入域确认；当前还不能区分性能天花板来自学生容量、教师分布、重建域偏差或 loss 平衡。

## 13. 历史权重检查入口

报告完成没有启动任何 GPU 任务。专家准备复现时可先做 CPU checkpoint 检查；完整训练须恢复下列依赖后再进入排队：

```powershell
# 只读权重元信息与摘要
python -c "import torch; p='runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt'; c=torch.load(p,map_location='cpu',weights_only=False); print({k:c[k] for k in ['step','params','arch','nodino']}); print('raw_stats',tuple(c['raw_stats'].shape),'priors',sorted(c['priors']))"

这些命令只检查历史 V32 checkpoint，不作为 E00 训练或恢复命令。E00 当前小步 warm-start 验收以[最终配方](../../training/V35_PRODUCTION.md)登记的结果和独立输出为准。
```

历史入口的 smoke 固定为 6 steps，正式默认 `updates=2800`；这些限制不描述 E00。当前训练配置、初始化方式和 warm-start smoke 结果以最终配方的机器记录为准。

## 14. 代码与报告索引

- E 学生/训练：[模型结构](../../../exp/v28_unified/student_models.py) · [E 训练循环](../../../exp/v32_nodino/train_ecore_nodino.py) · [V32资产和Q32拟合](../../../exp/v32_nodino/build_cnx_assets.py) · [ConvNeXt处理](../../../exp/v32_nodino/cnx_layout.py)
- 数据/teacher lineage：[V22 pool构建](../../../exp/v28_unified/phase3_4_5.py) · [teacher路线](../../../exp/v28_unified/teacher_routes.py) · [2-tier sampling与pixel/GAN实现](../../../exp/v28_unified/train_duel.py) · [V28目标与Student训练](../../../exp/v28_unified/train_student.py)
- 结构和先验：[C64与Haar](../../../src/utils/structure.py) · [V18 cache/split](../../../exp/v18/style_bank.py) · [CNX/Q32](../../../exp/v32_nodino/cnx_layout.py) · [A3/解析先验](../../../exp/v34_frontier/stage_a_startpoint.py)
- 证据：[V28阶段记录](../../archive/README.md) · [V32 Zero-DINO汇总](../../archive/README.md) · [V35 E/P因果报告](../../archive/README.md) · [P1报告JSON](../../archive/README.md) · [P7报告JSON](../../archive/README.md) · [论文](../../../icme2027/paper.tex)
- 独立的系统训练超参数说明：[HYPERPARAMETERS_AND_MUON.md](../optimization/training/HYPERPARAMETERS_AND_MUON.md)（其中 Reference E/One-shot 的值不等于此 closed-set V32 E）
