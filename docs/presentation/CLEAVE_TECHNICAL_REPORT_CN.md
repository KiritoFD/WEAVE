# CLEAVE：以选择性信息过滤实现实时风格迁移

## 摘要

CLEAVE研究闭集风格迁移中的一个问题：如何保留源图构图，同时释放源画派对生成结果的约束。系统分三处处理信息：以Stiefel结构条件削弱二阶通道风格泄漏，以E草稿和解析A3校准改变P重绘的目标起点，以紧凑S10B解码器控制最终输出响应。11.13M的E-Core提供单步高内容编辑，44.54M的P-Core负责强重绘，两路共享10.66M的S10B，测试时只需源图与目标画派标签。

完整Test750评测分别报告Cross600与Same150。历史P8主结果在s=1.00的Cross600 Top-1为69.67%；独立冻结部署消融为68.50%。固定P、噪声与强度，原图换E草稿提高54.00个百分点，但同时降低DINO-C；历史等内容对照在DINO-C=.61、保留A3时，草稿仍提高11.33个百分点。这支持三阶段系统中的目标起点作用，尚不能给所有部件建立统一贡献排名。本文区分历史结果、新消融执行状态与待检验机制。 [消融报告](../ablation/conclusions.md)

## 1. 引言

在受控实验中，单核流匹配模型从 0.13M 扩至 34.2M，从噪声生成目标画派的 Top-1 从 20.0% 升至 49.3%，同一模型从带噪原图编辑时却从 10.67% 降至 6.67%。强编辑时，源画派信号仍可通过结构条件的通道相关性和原图起点进入生成过程。解码器也能改变同一潜变量的目标画派表现。CLEAVE 分别在条件、重绘轨迹和解码端处理这些问题。

![Cross600 内容、风格与吞吐三联图](figures/pareto_overview_cross600.png)

图 1　Cross600 上的内容—风格前沿与质量—吞吐对比。SaMST 的离轴读数标在首面板左下。第三面板采用负对数综合分 Q，每条 CLEAVE 路径只画最高 Q 的一个实测点。 [All750 与作图数据](figures/pareto_overview.html)

## 2. 相关工作

Gatys等以深层特征统计定义风格重建[1]；AdaIN与StyTr²通过参考特征实现实时迁移[2,3]。StyleID和StyleGallery利用扩散特征与参考语义[4,5]，SDEdit则表明加噪起点会影响编辑与保真取舍[6]。CLEAVE采用离线闭集画派原型，将测试计算集中于源图编码、编辑与重绘。任意参考图迁移由独立CLEAVE-One评估，不能将闭集分类率直接解释为单参考忠实度。

## 3. 方法

![CLEAVE 双核架构](../icme2027/figures/fig3_prism_architecture.png)

图 2　完整模型数据流。A0 编码原图，冻结 ConvNeXt 从灰度图提取结构特征，E 按需输出图像或向 P 提供草稿，两路共享 S10B 解码器。

### 3.1 结构条件与画派原型

ConvNeXt 特征先降至 32 个通道。对空间中心化特征做薄 SVD，取极因子作为 Q32。在特征满行秩时，极因子的通道 Gram 为单位阵，空间排列仍可用于重绘。目标画派另有 K=8 个离线子风格原型，P 根据源图构图特征选择原型。 [Q32 方法](../method/STIEFEL_QUOTIENT.md)

设中心化特征F为32×N，薄SVD为F=UΣVᵀ，使用Q=UVᵀ作为结构条件。在满行秩时QQᵀ=I，这只约束所测二阶通道Gram，不意味着所有风格信息消失。接近秩亏时需同时检查数值秩与空间保真；Gram探针达到五类机会水平，也不能替代下游质量实验。

417维风格向量由Oklab颜色矩27维、两级Haar高频能量6维和RGB-ConvNeXt均值384维组成。原型库在训练侧构建，场景匹配按源图布局选择子原型；K1、随机路由、反向匹配和分量掩码分别检验数量、路由及特征的作用。当前生成器前向和损失为Zero-DINO，但历史教师/缓存含DINO血缘；冻结DINO裁判仍用于评测。

### 3.2 E 草稿、A3 和 P 重绘

E-Core 保留高分辨率结构路径，一次前向得到目标风格草稿。A3 保留草稿的高频亮度，将低频亮度和色度分别对齐到目标画派的离线统计。P 从加噪草稿开始重绘，仅在 16×16 瓶颈注入 Y16 与 Q32。生产调度使用四分支 CFG，名义六步含首步中点修正，对应 7 次批量 P 调用、28 次单条件等价 P 评估，再加 1 次 E 评估。 [双核传输](../method/DUAL_CORE_TRANSPORT.md) · [A3 定义](../method/ANALYTIC_ANCHOR.md)

E的源高频门控为1−.8λ；内部色度预热与噪声幅度分别为.35λ和.12λ。这些设计允许随强度释放源纹理，λ=0保留恒等边界。P的32×32和64×64层不直接接源高频跳连，避免绕过粗结构瓶颈重新锁定源风格。上述动机仍需门控、路由和训练态结构对照检验，不能仅由架构图证明。

### 3.3 S10B 解码

S10B 将标准解码器从 49.49M 剪至 10.66M，A0 编码器保留原容量。固定 P8 latent 的三档对照中，S10B 的目标画派 Top-1 增加 7.33～12.17 个百分点。独立的 P2 计时中，纯解码快 3.43 倍。 [S10B 方法](../method/SPECTRAL_DECODER.md)

生产流程为Taylor通道剪枝后，以真实RGB的L1+.5·LPIPS(AlexNet,512px)恢复。Haar-HF仅参与Taylor重要性校准，没有用于生产恢复loss。整体decoder替换同时改变宽度与训练响应，不能证明某一高频带是唯一中介。解码项目scaled latent时除以.18215，且checkpoint的post_quant_conv只应用一次。官方SD0完整VAE不是production A0同初始化，后续机制矩阵须取得配套权重和训练缓存。

## 4. 实验

### 4.1 协议与主结果

Test750 以 150 张源图分别匹配五个目标画派，Cross600 为跨画派主读数，Same150 独立报告且正常经过模型。冻结裁判评估 DINO-C、DINO-S、CSD Top-1 与 LPIPS。下表均为 Cross600 实测档位，Seedream 使用 576 个有效任务。 [评测协议](../exp/EVALUATION_PROTOCOL.md)

DINO-C衡量内容特征相似度，DINO-S为相对画派库的风格特征读数，CSD Top-1为五类目标识别率，LPIPS衡量与源图的感知距离。分类率上升可能伴随内容下降，因此采用多指标前沿和共同DINO-C比较。Test750用于过研发选型，不能称为盲测；95%区间按150源图簇配对重采样2000次，不包含训练seed方差。

| 方法 | DINO-C ↑ | DINO-S ↑ | CSD Top-1 ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| StyTr² | .7023 | .4074 | 39.50% | .7386 |
| Seedream 4.5 | .7343 | .3885 | 37.33% | .5202 |
| StyleGallery | .6113 | .5604 | 52.50% | .5576 |
| E，λ=.75 | .7204 | .4671 | 45.33% | .4734 |
| E→A3→P，s=.85 | .6514 | .5261 | 57.83% | .5473 |
| E→A3→P，s=1.00 | .5502 | .5597 | 69.67% | .5960 |
| E→A3→P，s=1.50 | .3435 | .5919 | 91.17% | .7233 |

在 StyleGallery 的内容锚 `DINO-C=.6113`，CLEAVE 插值得到 Top-1 62.52%（+10.02 个百分点），DINO-S 为 .5394（−.0210）。前者衡量目标画派分类，后者反映风格相似度。 [主结果来源](../performance-final/04_EVIDENCE_AND_TUNING.md)

本表CLEAVE行属于历史P8/P9主结果协议。下节的25臂采用独立冻结部署管线，其s=1.00为68.50%、DINO-C=.5555；本表为69.67%、.5502。两套结果分别保留，不能互换绝对数值，也没有用这1.17个百分点证明复现误差。后续新消融以release、checkpoint、任务及裁判哈希对齐自己的共同基线。

### 4.2 消融

![ICME 四组机制对照](../icme2027/figures/fig2_mechanistic_evidence.png)

图 3　ICME 原图包含条件过滤、起点、容量和解码器对照。下表给出最终部署配方中的起点消融。

| 重绘起点（同一 P、s=1.00） | DINO-C ↑ | DINO-S ↑ | Cross600 Top-1 ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| 原图 | .7457 | .4750 | 11.83% | .2856 |
| 原图 + A3 | .6901 | .4961 | 40.67% | .4989 |
| E 草稿 | .5427 | .5491 | 65.83% | .5784 |
| E 草稿 + A3 | .5555 | .5572 | **68.50%** | .5918 |

固定强度下，单换E草稿为 **+54.00 pp** [50.50,57.33]，伴随DINO-C−.20308、LPIPS+.29286；在E草稿上加A3为 **+2.67 pp** [.50,4.84]。A3在原图起点的收益为+28.83 pp，起点×校准交互为−26.17 pp，说明两个模块作用不能相加。此处采用2026-12-06的150-source、2000次配对复算；旧汇总区间[.33,5.00]保留在原始历史文件中，不混用为同一次统计。 [25臂消融](../exp/data/3060_v35_ablation_full.json)

历史P8/P9c的22份同序评分还支持等内容比较：DINO-C=.61时，完整起点比原图 **+35.62 pp** [32.20,38.76]；保留A3、只换E草稿 **+11.33 pp** [8.73,13.88]。每次源图重采样都重算曲线和插值，锚点需共同实测覆盖。这是另一套历史管线的证据，不能填作新A4结果。 [等内容复算](../exp/data/p9_anchor_equal_content.json)

| 原型、瓶颈与引导 | 完整配置 → 消融的 Top-1 | DINO-C |
|---|---:|---:|
| s=1.50，K8 → 单一类均值 | 90.50% → 96.17% | .3410 → .3182 |
| s=1.50，K8 → 仅目标类别 | 90.50% → 68.17% | .3410 → .4143 |
| s=1.00，去掉 P 的 Q32 | 68.50% → 79.50% | .5555 → .4203 |
| s=1.50，四分支组合 → 只用全条件分支 | 90.50% → 64.83% | .3410 → .4491 |

固定强度下，类均值和移除Q32都提高目标识别率，内容分同时下降。这是固定checkpoint对分布改变的响应，不能推出训练时结构输入无用。新A2/A4将比较完整曲线与共同内容点，C3另用同种子重训检验结构必要性。

| 其他消融 | 受控对照 | Cross600 Top-1 差值 |
|---|---|---:|
| P 容量 | 固定 E+A3，22M → 44M，s=1.00 | +2.67 pp |
| Stiefel | 同训练 seed，白化 → Stiefel，s=1.00 | +6.67 pp |
| S10B | 固定 latent，原解码器 → S10B，s=1.00 | +12.17 pp |
| E 损失 | λ=.75，八臂析因的 GAN / Moments / GSS 主效应 | +13.71 / +11.71 / −8.71 pp |

E 损失对照使用一个训练 seed，并关闭 Patch-SWD。 [消融明细](../exp/CLEAVE_ABLATION_AUDIT_AND_PLAN.md) · [训练损失原表](../CLEAVE_R6.1_RESULTS_20261203.md)

上述容量、Stiefel、decoder与E损失来自不同训练/权重或固定latent实验；最后一行为历史4090单seed析因，不能与3060的起点+54 pp排成统一贡献榜。E正式checkpoint为2800更新、EMA beta=.994，P最终checkpoint为3500更新；恢复同预算训练需新的共同step0和完整随机状态，不能仅凭已交付EMA复现训练轨迹。

### 4.3 新消融结果与双卡执行状态

截至2026-12-07 20:00，新矩阵 **baseline9+A1 32+A2 55+A3 29，共125/177臂** 已回收并通过验收，包含93,750条任务评分。每臂核验750个同序唯一task、150源图、Cross600+Same150、各目标画派Cross120，以及逐指标有限性、臂合同、checkpoint/manifest哈希和PNG像素hash metadata；PNG保留在3060，本地保留评分与metadata。新共同基线P s=1的Top-1为68.33%，与上节两套历史结果分列。[完整新矩阵指标](../ablation/metrics.md)

| 新实验，同强度s=1 | ΔCross600 Top-1，pp [95% CI] | 可支持的判断 |
|---|---:|---|
| raw起点：完整A3 vs不校准 | +28.50 [24.33,32.67] | A3在raw起点具有较大条件收益。 |
| E起点：完整A3 vs不校准 | +2.00 [−.17,4.33] | 本次区间跨零；历史显著区间不能替代它。 |
| production K8：random vs matched | +.33 [−1.17,2.00] | 此工作点未证明内容匹配提高目标分类率。 |
| 同重聚类bank：K1 vs K8 | +3.17 [1.50,4.83] | 分类收益伴随内容工作点变化；需等内容比较。 |
| 同K8参照：屏蔽CNX384 | −10.17 [−13.00,−7.33] | 固定P依赖该输入，尚非训练必要性结论。 |
| 同K8参照：仅CNX384 | +.67 [−.67,2.00] | 未证明简化条件优于完整417D。 |

各区间采用150-source、2000次配对bootstrap，估计固定权重的任务来源不确定性。A2的重聚类K8与production K8为不同参照，不能合并分母；曲线全部实测点已进入Pareto图，A4共同内容锚点尚待完成。[新结果与归因边界](../ablation/conclusions.md)

新A3实验族进一步检查E门控、空间路由、色度与噪声；这里的族编号A3与解析校准器A3分别指代实验集合和模块。在E λ=.75处，gate_locked相对共同基线的Top-1为−2.33 pp [−4.50,−.17]，DINO-C+.00793；gate_off、no_route、no_chroma、no_noise分别为−1.50、+1.33、+1.17、+.33 pp，各区间跨零。五个变体经校准→P、s=1后的分类区间也全部跨零。下游P可能减弱局部E干预的分类响应，但这些固定权重结果不证明训练部件可删；全部内容与LPIPS效应保留在指标表，等内容比较需A4。

3060的A队列共177臂×750任务。原运行先后遇到CPU内存不足、机器重启、线程创建失败及中断遗留的未登记PNG冲突，原日志和图片保留；18:29同合同恢复，19:51核实165完整生成臂、123750张登记PNG、126份评分、4族统计及真实裁判进程；A4已生成，评分及A5仍待完成。生成batch8、裁判microbatch16，生成器退出后才启动裁判；已完成臂的hash验证时间不作为新生成吞吐。

用户新增授权后，4090在独立冻结release内运行B1四格，每格2800更新，batch96/micro32/pixel4、BF16，保留online及六条EMA，既有山水服务持续运行。原四格已全部TRAINED，但seed标签未贯通实际RNG，仅登记为现有scratch配方审计。新独立release在19:06通过CUDA smoke2，19:07开始42/43/44各7个B1/B2臂；19:56seed42 full/off各2800更新完成，共同init及最终checkpoint已核，noGAN继续训练。full/off纯训练24.47/23.79分钟，21臂训练预计12月8日02–05时完成；实际trace与正式Test750评分继续验收，不能把训练完成等同质量结论。[训练合同](../ablation/training_contract.md)

| 阶段 | 要回答的问题 | 当前证据状态 |
|---|---|---|
| A1–A5 | 校准×起点、K/路由/417D、E门控、结构与CFG等内容比较、正确/错误条件2×2 | baseline/A1/A2/A3共125臂验收；A4/A5待整族验收。 |
| B1–B4 | 同初始化的SWD、GAN/判别器、LCN与Pool C | 原四格已TRAINED；实际三seed B1/B2已运行，B3/B4待执行，正式评分待核。 |
| C1–C4 | 校准/剪枝/恢复、E拓扑、P瓶颈、rank与条件主干 | 尚未运行；C1配套A0/训练缓存缺失，主干更换需匹配下游训练。 |
| 多seed | 核心E/P臂seed42/43/44的均值与标准差 | 尚未完成；源图bootstrap不能替代训练重复。 |

完整合同、臂数、缺失依赖及每小时维护见[实验计划](../ablation/plan.md)与[进度](../ablation/progress.md)。每族须通过750同序/600+150核验、配对统计与Pareto登记；未覆盖的内容锚点标无有效估计，不外推。3060继续A、4090推进训练，每张卡内部串行；活动release的源码、配置、batch和precision保持冻结。全A/B/C与三seed完成前，报告持续区分已验收结果、正在训练与待运行实验。

## 5. 泛化评测

在含 38 位未见源画家的 Artist-Holdout-750 上，s=.85 和 1.00 的 Cross600 Top-1 为 63.07% 和 72.40%。CLEAVE-One 在训练留出的 WikiArt 五画派上以单张参考图取得 54.83% Top-1，对应错参考为 4.17%。同参考、等内容的实例风格相似度仍低于 StyleGallery。 [独立审计](../CLEAVE_PAPER_REVIEW_R3/EXPERIMENT_MATRIX_STATUS.md)

![ICME 同一源图的强度扫描与三组跨画派样例](../icme2027/figures/fig5_qualitative.png)

图 4　上排为同一古典画作的强度扫描，下部为三组跨画派迁移及参考扩散基线。

### 5.1 山水图像对比

从推理服务的 36 张预置照片中挑选 10 张 CLEAVE 出图较好的样例，优先保留画派特征鲜明且主要构图清晰的结果。图中展示水墨 4 张、浅绛 3 张、青绿 3 张。每行使用同一张原图。StyTr²、AesPA-Net 和 StyleGallery 共用同行参考图，CLEAVE 接收该参考图所属的目标画派标签。 [样本与运行记录](../exp/SHANSHUI_BASELINE_COMPARISON.md)

![山水风格迁移图像对比，前五张照片](figures/shanshui_comparison_1.png)

图 5　推理服务预置照片对比（前五张）。可对照黄山云海中的峰形、长江峡谷的水道和雁荡山的前景枝叶。

![山水风格迁移图像对比，后五张照片](figures/shanshui_comparison_2.png)

图 6　推理服务预置照片对比（后五张）。可对照浅绛样例中的独峰和峡谷，以及青绿样例中的树枝与建筑位置。

## 6. 效率与部署

独立 E 只需一次生成前向。重绘路径的四步积分通过六档中的五档，s=1.25 由五步通过。单分支蒸馏在 s=1.00 / 1.50 的 Top-1 分别下降 3.17 / 7.83 个百分点。 [部署实测](../system/optimization/3060_DEPLOYMENT_RESULT.md) · [步数试验](../system/optimization/3060_R6_LATENT_RESULTS.md)

## 参考文献

[1] Gatys L A, Ecker A S, Bethge M. Image Style Transfer Using Convolutional Neural Networks. CVPR, 2016.

[2] Huang X, Belongie S. Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization. ICCV, 2017.

[3] Deng Y, Tang F, Dong W, et al. StyTr²: Image Style Transfer with Transformers. CVPR, 2022.

[4] Chung J, Hyun S, Heo J P. Style Injection in Diffusion: A Training-Free Approach for Adapting Large-Scale Diffusion Models. CVPR, 2024.

[5] He B, Ye Y, Liu C, et al. StyleGallery: Training-Free and Semantic-Aware Personalized Style Transfer from Arbitrary Image References. CVPR, 2026.

[6] Meng C, He Y, Song Y, et al. SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations. ICLR, 2022.

文献条目对应仓库[BibTeX](../icme2027/refs.bib)；详细系统、训练与数学资料见[英文论文工程](../icme2027/README.md)及各方法页。
