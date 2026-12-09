# CLEAVE / WEAVE 实验台账

> **R6.3状态更正（2026-12-08）**：计划文件含2026-12-04 22:19历史执行增补；该记录所链接的结果报告与raw尚未在当前checkout独立核验，以下“计划”表示未完成本次独立验收，不表示完全没有历史运行记录。当前消融状态见[消融进度](../ablation/progress.md)。

> **先读摘要：** 当前采用结论、主要正/负结果、未验收线和文档路径见[实验总括与索引](EXPERIMENT_OVERVIEW.md)。本页是科学问题详细台账，不是实时运行面板。

本台账按照研究问题而非迭代编号组织，并将版本号保留为实验标识。每个阶段只摘要最能改变方法判断的实验。指标不能跨协议直接排序。早期报告的 all-750、600/150、Quick200、V9 双域 60 任务，以及后期 Test750 的 Cross600 / Same150 是不同口径。

权威的规范化实验、训练run和评估工作点分别见[研究索引](data/research_experiments.json)、[唯一训练run表](data/research_run_index.csv)、[评估工作点表](data/research_eval_index.csv)及[来源覆盖表](data/research_source_coverage.csv)。原始175106行来源总账仍见[运行总账与清理记录](WEAVE_RUNS_INVENTORY_20261209.md)。旧[experiment_index.json](data/experiment_index.json)仅保留20个示例，作向后兼容/导航，不能用于实验覆盖计数。历史证据优先看原报告或逐任务结果，当前系统身份与配方以[整体报告](../system/OVERALL_REPORT.md)和[V35 Production](../training/V35_PRODUCTION.md)为准。

## 证据和状态约定

`adopted` 表示当前生产或正式研究协议已采用，`candidate` 表示证据支持继续考察但未完成全套验收，`rejected` 表示指定假设、训练配方或具体实现未过其门槛，`incomplete` 表示未执行、被中断或缺少必要的完整证据。拒绝只针对所测路线和条件，不外推为一般定理。

质量结果应注明任务集、指标、强度、解码器及权重类型。参数量、纯训练时间、阶段墙钟、峰值显存和推理 NFE 分开记录。置信区间若按源图配对 bootstrap 计算，只表示固定 checkpoint 下的任务抽样不确定性，不代替训练种子方差。

## 证据范围、唯一实体与覆盖状态

规范化索引为专题考古实体，不是自动把每一来源JSON或指标行提升为实验。训练run身份依据唯一训练过程、初始状态、seed、配置/源码及状态证据；同一run的arm、EMA、checkpoint另行链接。推理干预不计为新训练run。评估点由checkpoint/system、protocol、dataset/task ids、strength/solver/decoder/referee组成；同权重跨强度是多个工作点，一个任务表的重复summary不重复计数。每项来源保留path及pointer/行号，并注明primary/report/register/code等级。缺失身份或文件当前不可访问标为partial/unknown；忽略路径快照与Git HEAD需分开。

[Source inventory](data/source_inventory.csv)列举本工作树受限范围的源路径及HEAD状态，专题标签为调度用途，不是实验分类；[coverage表](data/research_source_coverage.csv)报告JSON提取层和专题映射覆盖，两种单位不同。当前需要优先解决的缺口：早期V4–V11原始run报告多缺失，数值是本地二手摘要；V15–V18有评估JSON但训练seed/config/checkpoint链不全；部分V35唯一原始报告在冻结或忽略的run/archive路径；R5-WikiArt/P2A资产包仍未完整拉回；若干ShanShui配置不在记录HEAD，主分片用冻结前读到的报告、需显式标为工作树/注册表来源，不得写成Git可复现。

## 2026-12-08部件消融增补（历史验收记录）

该日期快照记录新冻结A矩阵177/177、132,750条评分以及A4等内容/A5交互统计验收；旧batch96 seed42的B1四格40点和B2三变体30点共52,500条同序Test750评分。两组均为一个训练seed的任务源簇区间，不能替代三seed方差。原文所述E21/P12队列状态是2026-12-08快照，不代表当前GPU进程状态；当前实验完成度以各评测证据及独立progress报告标注日期为准，不以旧“RUNNING”字样宣称在跑。[完整指标](../ablation/metrics.md) · [结论与配对区间](../ablation/conclusions.md) · [消融状态时间线](../ablation/progress.md)。下文20项机器索引是代表性历史研究，不冒充当前全量矩阵。

## 实验身份、来源等级与重复计数

权威机读索引区分专题family、run reference、checkpoint/EMA reference和eval workpoint，不把表格行数相加成实验数。**70个curated family bundle不是70个唯一科研实验；196条run reference不是196个unique训练run。**activity分层有78条unknown、76条reported training attributes、27条unverified training prose、10条inference/measurement、5条failed/planned。153条非推理且非failed/planned run reference缺seed或初始化；unique训练过程总数仍未知。69条checkpoint reference按路径/step/type收束：47条无路径、15条仅在12/09 4090 inventory snapshot出现、3条未出现在该snapshot、2条为本地文件、1条external/frozen、1条是manifest而非checkpoint文件；snapshot出现不表示当前仍在。366条eval reference不是366个独立task/evaluator合同。源文件行/pointer、EMA、strength和重复summary不生成额外训练run。详见[规范化索引说明](data/research_index.json)与子表。

早期版本的存储/审计/消融页已将可恢复的独有结论迁到[12-10权威收尾/历史基线](WEAVE_CLEANUP_PROGRESS_20261210.md)、[消融结论](../ablation/conclusions.md)、[本台账](EXPERIMENT_LEDGER.md#补充部件证据与限制)与对应方法页。**2026-12-05历史交付核验的42份活动文档/315链接范围，不是当前全仓验收；旧25臂队列和批处理说明是2026-12-07历史状态，不是当前队列参数。**旧审计路径可由Git恢复，但不再作为活动入口。生产与候选结论都不从过期roadmap继承。

### 补充部件证据与限制

以下历史部件观察来自不同版本、checkpoint、训练seed和评测管线。它们不是一张共同排序表；每行只支持其对应对照。P1、独立3060冻结P1和P8/P9c等内容统计应看[消融结论](../ablation/conclusions.md)，原始逐臂与B3摘要分别保留在source-of-truth数据。

| 部件 / 问题 | 已测证据 | 当前判读与边界 |
|---|---|---|
| E草稿与A3起点 | P1固定44.54M P、noise/schedule、s=1时source/chroma/E/E+A3 Top-1=10.17/17.17/66.17/69.00%，E相对chroma +49.00pp，source-cluster CI[45.50,52.33]。加A3对E +2.83pp。错误P/草稿控制分别为53.00%/3.67%，正确正确69.00%。 | 这是4090冻结P的指定起点干预；内容随latent改变，不是matched-content全面优势。文档曾对A4/A5 wrong-label定义写反，现按P1 arm spec修正。另一3060部署矩阵使用不同报告/管线，不当作同一训练重复。[P1定义](../system/final/04_EVIDENCE_AND_TUNING.md) |
| Stiefel Q32 | 5类Gram probe raw/PCA/whiten/Stiefel=91.33/95.00/95.67/20.67%（chance20%），spatial probe仍76.33%。P4共同seed20262134的s=1 Stiefel相对白化Top-1 +6.67pp [4.50,8.83]，DINO-C低.0302、LPIPS高.0123。 | 支持抑制被测Gram泄漏及指定效应，不表示移除所有风格信息；P3 Q0复用seed不同，训练seed不由image bootstrap覆盖。 |
| K8路由 | 连续417-D/1101-D条件在所测matched-C点DINO-S比离散K8低约.0128。冻结25臂K1 class mean在s=1.5 Top-1比scene-K8高5.67pp [3.50,8.00]，但DINO-C低.02279、DINO-S高.03112、LPIPS高.01242。 | 区分K1/K8类别均值控制与连续向量比较，不泛化到全部连续条件或跨域。看[25臂全矩阵](data/3060_v35_ablation_full.json)。 |
| 16×16 Y16/Q32瓶颈 | P仅在16×16瓶颈注入Y16与Q32；已测训练中的Q64/32×32 adapters未改善matched-C前沿。冻结`s=1`去掉Q32后Top-1+11pp、DINO-C .5555→.4203。 | 更高分类可能伴随内容丢失。训练adapter、冻结推理置零、A4等内容干预回答不同问题；不作结构输入训练可删除的因果判断。 |
| 四分支CFG | 所测单分支蒸馏学生相对4B教师，s=1/1.5 Top-1低3.17/7.83pp，未通过全谱替换门。 | 同时改变训练目标/权重，不能替代1B/2B/3B/4B冻结权重组合，也不否定其他学生目标。 |
| 22.29M→44.54M P与双核 | C0→C2同配方s=1.5约76%→91.17%；B3在固定E+A3起点下s=.85/1扩容+1.17/+2.67pp，起点改动分别+53.00[48.67,57.33]/+58.50[54.83,62.00]pp。Unified58M与E+P同C=.50 Top-1 55.63/76.47%，s1.5 74.67/91.17%。 | B3容量点差未给train-seed不确定性；共享58M未复制E的1-NFE草稿监督。都只支持已测配方，不推出容量单调或任意共享主干失败。[B3明细](../ablation/conclusions.md#历史-v35-起点与容量交互) |
| S10B Decoder | 固定P8 latent下相对SD-VAE，s=.85/1/1.5 Top-1 +7.33/+12.17/+8.33pp；参数49.49M→10.66M。 | decoder替换同时改多层，模块耗时不是RGB端到端；不把质量差异归因Taylor剪枝单因子。[Decoder谱系](../method/SPECTRAL_DECODER.md) |
| A0 Encoder / enc20 | A0 FP16 TRT在6个预注册点通过质量非劣门；enc20为1 pass/4 reject/1 inconclusive；enc10 decoded MAE训练侧128图3.222，劣于enc20 2.682，未进入正式Test750。 | 仅采纳过门的推理实现；enc20负向候选不证明所有encoder压缩无效，enc10属于未进门而非Test750判负。[部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md) |
| E RGB Moments/GSS/GAN | R6.1 4090 seed42、Patch-SWD-off E八臂中Top-1主效应GAN+13.71pp、Moments+11.71pp、GSS−8.71pp；Q变化+.43964/+.31936/+.01718。 | 单seed且非Production SWD配置；不是等内容/跨seed普遍收益。[R6.1完整结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| P S10-SWD-off | 单历史臂五档Top-1差约+.17,+.67,+1.83,+.17,−1.50pp，训练约快30%。 | 对照跨seed及trainer revision，属候选而非等效或Production替换；SWD不在推理路径。 |
| 长度/LR/optimizer | R6.1 18臂、144 Test750端点：P2500在s=1比P111 Top-1+6pp但Q−.04499；P5000多项更差；E长训不一致提高Q。 | 单seed、EMA/强度依赖，不建立单一停止规则或“越久越好”。 |
| 3060 compile/TRT | compile_ps E lambda=.75与P s=.72各自完整750任务过非劣门；A0 TRT FP16六点通过。Full TRT未完成全谱质量采用。 | 仅限设备/端点/冷热时延和质量门合同，不将两点外推至全strength。 |
| R3 B3 | 8臂×750，见[历史起点×容量表](../ablation/conclusions.md#历史-v35-起点与容量交互)。 | 另有R6纯latent E四臂/单seed/两EMA/56个Test750点评估，缺第二训练seed及独立RGB-loss问题；R6积分历史覆盖为4/6步强度，s=1.25另测5步、3步未测。这是旧覆盖快照，不是当前运行状态。 |

历史旧25臂只完成与当时数据合同相同的冻结权重矩阵；其中14/25臂仍保存PNG/meta，11/25只有评分且原像素不可复核。C1/C2生成eager/batch4，C3/C4续跑compile/batch8，比较chunk时须披露该合同差异。[完整指标](../ablation/conclusions.md#历史25臂的生成与评分存储合同)

## 按科学问题整理的实验脉络

| 科学问题 | 代表实验与发现 | 当前判定 | 主要证据 |
|---|---|---|---|
| 保留高频源信息能否增加风格迁移？ | 早期空间高频支路 DINO-S 达 0.4901，但 DINO-C 仅 0.4043、LPIPS 0.5382。按子带聚合的支路在同一历史设置下取得 DINO-S 0.4886、DINO-C 0.7981、LPIPS 0.2966。增大残差不能稳定改善整体前沿。 | 子带及结构约束比无约束空间注入稳健。历史裁判与任务口径不可与现行 Test750 混排。 | [早期实验考古](../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 拼贴伪 GT 是不是可靠监督终点？ | V4 发现迁移量约 93.34% 落在 LL，P5 名义 25% 的 patch 覆盖实际约 23.40%，样本可达风格收益仅保留约 53.8%。S1 的 Cross600 DINO-S 0.3747、DINO-C 0.8621、LPIPS 0.2515，未过预设门。 | 必须同时检查伪标签语义、空间覆盖和模型可达性。 | [V4/V5 考古](../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 更强生成先验或更大网络能否解决端点问题？ | V5 latent Oracle 多臂的目标 ΔT 大多在 ±0.01，Route C 双种子 Cross600 ΔT +0.0289，但 DINO-C .8093、DINO-S .4162，未过完整成功门。 | V5 只否定该监督终点与预算，不构成 latent 不可迁移定理；后续监督目标需重新定义。 | [V4/V5 考古](../archive/historical/early-research/1111/weave/01_early_model_and_v4_v5.md) |
| 直接映射、ScoreDiff 和判别方向能否给轻量模型强风格梯度？ | V6 Score Difference 12 步强迁移在原报告口径下 Top-1 .2370、DINO-S .8469，但 DINO-C .9125、与同风格/去风格基线不可混比。R1 Oracle 将 Q2a 直接模型 Cross600 Top-1 从 6.0% 提至 34.3%，同时内容与 LPIPS 代价明显。R2 蒸馏没有达到 R1 教师水平。 | Oracle 能帮助定位可用编辑方向；蒸馏不自动保留教师收益。R2 某些早期 CI 的 cluster 重采样实现有缺陷，微小差异不应宣称显著。 | [V6/R1/R2 考古](../archive/historical/early-research/1111/weave/02_v6_direct_scorediff_ablation.md)、[R1/R2 报告摘要](../archive/historical/early-research/1111/weave/04_r1_oracle_distill_r2.md) |
| KDE、检索目标、DWT 或 DINO 密度监督是否改善特异迁移？ | V7–V11 多条路线在各自 50/200/600/Quick200 设置中出现生成崩塌、保守无操作、恢复对齐而非目标特异性，以及目标分布指标与下游识别不一致。V10 混合采样将 Quick200 Top-1 约 .11 提至 .13，但未解决 Rococo 等困难类。部分 SWD 梯度曾为零，不能按原错误实现作无效结论。 | 多数路线未采用；保留机制负结果，修正实现问题后的局部对照单独解读。 | [V7–V11 汇总](../archive/historical/early-research/1111/weave/03_v7_to_v11_distribution_routes.md)、[总性能账本](../performance/MASTER_LEDGER.md) |
| 自配对 Flow Matching 学到生成能力，是否等于跨风格编辑？ | V15–V18 的自配对与去风格控制表明二者并不等价。扩容到 34.2M 的一臂在 τ₀=0 自配对生成 Top-1 达 49.3%，但 τ₀=0.7 编辑为 6.67%；V18 自配对控制约 18.67%。V17 P2_S4 在其 750 评测为 13.33%。 | 源风格后验锁定和监督目标是关键问题；这些结果限于对应配方与强度。 | [历史结论总账](../performance/MASTER_LEDGER.md)、[阶段考古](../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md) |
| 内容条件是否泄漏源风格二阶统计？ | V19–V21 的对角白化仍保留通道协方差，留出 Gram probe 可达 92.33%。Stiefel 极分解 Q32 将 Gram 分类压至约 20% 随机水平，报告数值误差约 2.21×10⁻⁴。空间布局 probe 仍约 76.33%。 | 支持“消除所测二阶 Gram 风格信息”，不支持“完全去除所有风格信息”。 | [总性能账本](../performance/MASTER_LEDGER.md)、[架构报告中的 Q32 核查](../system/final/01_E_CORE.md) |
| 不对称 E/P 双核如何分担任务？ | R4.1 78 项队列含复用/缺口，结论为局部工作点改善但没有全谱支配 V35。其双核强风格 s=1.5 Top-1 91%，续训 E+P 候选87%，内容/LPIPS有改善而识别下降。V35 固定 P 起点干预中 s=.85 raw-source/正确条件 Top-1 2.50%、E+A3 草稿55.00%。E 11.13M、P 44.54M。 | 生产采用 V35 的 E-only 与 E→A3→P 分工。实测支持当前任务和路径的职责设计，不能推广为所有单核架构都不可行。 | [R4.1结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3证据账本](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md) |
| E 草稿和 A3 解析重构是否改变 P 起点？ | A3 不引入参数，以亮度与色度统计重构草稿。R3账本报告其在对应V34实验、匹配内容C=.50/.61/.70下 DINO-S 分别约+.0104/.0107/.0090。V35评测中 E+A3 输入同一冻结P后，s=.85 Top-1 55.00% 相对仅E草稿 51.67%。 | A3 已是生产接口；定点结果支持当前配置，V34等内容结果和V35固定强度结果分开报告。 | [V35实际端点](../../runs/v35_final/p9_paper_audit_report.json)、[R3机制审查](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)、[系统复现接口](../system/final/03_SYSTEM_AND_REPRODUCTION.md) |
| Pool C、模型容量和训练长度如何改变编辑前沿？ | V28/V29将自配对流扩展为teacher pool与Pool C端点组合；冻结新域“R5-WikiArt”是不同数据/配置/run namespace；V29多臂3500步的目标Top-1高于各自5000步观测值，例如P2b s100 71.17%→66.83%、P3 72.67%→67.17%、P4 75.50%→70.83%。V34同配方扩容22.29M→44.54M使 s150 Top-1 从约76%升至91.17%。R6.1另有独立2000/2500/2800/3500/4000/5000步和密集单轨迹测量，曲线非单调。 | 单组时长和扩容结论限于特定模型/训练轨迹；尚未证明 Pool C比例的训练seed级独立因果。密集 P111 轨迹只支持候选区间，不能当在线早停。 | [V28–V35考古](../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md)、[R6.1完整结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[V35训练证据](../system/final/04_EVIDENCE_AND_TUNING.md) |
| 旧R5 scratch search（非R5-WikiArt）学习率、β₁、loss 和 EMA 扫描是否产生新生产配方？ | R4.1的完整分析在339份full750逐任务评测中报告多个指标权衡，队列 `COMPLETE_WITH_GAPS`，没有变体全谱超越原版。R5中E01在λ=1 Top-1 +4.17pp [1.50,6.83]且LPIPS−.0033，低档无同向收益；E02在λ=.75 Top-1 +4.83pp但DINO-C−.0131、LPIPS+.0160。P04 0.5× LR在s=1.5 Top-1 +12pp伴随DINO-C−.0222、LPIPS+.0075。 | R5 E01/P04保留为各自强度取向的候选，未进入生产。不同EMA权重并非训练seed复现；R6.1有自己的独立合同，不覆盖旧单seed结果。 | [R4.1](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R5训练成本](../system/optimization/training/R5_TRAINING_COST.md) |
| 剪枝 Decoder 是压缩还是质量机制？ | S10 结构剪枝与真实 RGB L1/LPIPS 恢复将 decoder 从49.49M减至10.66M。V35固定 latent/schedule下，P s=.85时S10B相对SD-VAE的目标Top-1 +7.33pp，DINO-C −.01477、DINO-S +.00786、LPIPS −.00252，源图聚类 CI 均见汇总；s=1.00的目标Top-1差+12.17pp。 | S10为统一研究解码协议，具有明确指标取舍，不能称所有维度占优。 | [Decoder训练与复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3固定latent审计](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/05_3060_S3_4H.md)。原 historical/v6 评分路径不在当前 checkout，因此训练早期细节按当前交接文档和R3复核为准。 |
| E-Core 是否可删像素监督或分布约束？ | R6 3060 纯 latent 四臂不计算 RGB moments、GSS、GAN，λ=.75 的 E-only Cross600 Top-1 约 26.25–28.83%，错目标 2.50–3.67%；固定 P 接 E 草稿为 42.75–45.83%。这证明 latent 目标有条件响应，但不能识别 RGB 监督各自贡献。R6.1 E 消融显示 GAN-only 的 Q 高于完整臂但 Top-1 低，Moments+GAN 在识别率上有利。 | 尚无 E-Core RGB loss 全面可删的证据。R6.1 E 臂单 seed、固定 Test750。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md)、[R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| P-Core 训练能否去掉昂贵的 S10 SWD？ | 单个 R6.0 No-SWD 3500 步臂在匹配 P8 Final Schedule 上，与现存 P8 SWD-on checkpoint 配对。五档 Top-1 变化约 +0.17、+0.67、+1.83、+0.17、−1.50pp；内容/LPIPS 多数有利，风格 DINO 差异较小。比较跨种子和 trainer revision。 | P SWD-off 是强候选，非独立种子等效或正式替换。SWD 不在推理路径，不影响推理速度。 | [SWD 消融报告](../performance/swd_ablation/README.md)、[配对分析](../performance/swd_ablation/analysis.json) |
| 训练时长、batch、优化器与 EMA 如何影响质量？ | R6.1 完成18臂、56,700 updates、144个Test750端点评测。P2500 比 P111 的 s=1 Top-1 +6pp、Q −.045；P5000 在 s=1 的 Q、Top-1、LPIPS 均差于 P111。E 更长训练提高 Top-1 但不一致提高 Q。B256 micro 比 B128 micro 吞吐约 +0.31%，显存增加约10.06 GiB。 | 训练峰值随质量指标和强度改变，不支持“越久越好”或一个指标决定全谱选点。EMA/online 不是独立种子。 | [R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[兼容样例索引](data/experiment_index.json) |
| EMA、Online 与内部早停信号能否替代固定周期选择？ | R4/R5的EMA β与ramp评价主要在固定训练轨迹内比较权重；它们不是独立训练重复。R6.1 P111密集fixed_996曲线在已测点 s=.85 Q峰为2800步、s=1 Q峰3200步、Top-1峰约1900步。CPU probe仅一条轨迹，且草稿、τ₀、引导和主评测不匹配，2800步 SHA 未验证。 | R6 自动stop尚无跨seed、前瞻因果预测和净成本验证。R6.3文档为计划且明确只做shadow，不是已完成实验。 | [R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R6.1结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[R6.1早停分析](../performance/data/r6_1_early_stop_analysis_20261203.json)、[R6.3计划](../archive/historical/experiments/r6_3/CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md) |
| P-Core 能否仅用 latent Flow Matching 训练？ | R6 在3060上做四臂、共享初始化/数据/随机流的 2,800 update Huber×Haar 因子对照。Haar .20→.40 在 λ=.75 令 Cross Top-1 +2pp，同时 DINO-C −.02279、LPIPS +.02616。 | 纯 latent 路径对目标条件有响应，但强度增益伴随内容成本。R6 主结果是 E-only 与固定 P 诊断，并未证明它可替代生产 P。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md) |
| 积分步数、CFG 与实时推理如何折中？ | 固定 V35 权重的 R6 3060 配对 Test750 对照中，四步在6档中5档通过预设非劣门，1.25档未过 Same150 门；五步补测后通过。四步每图20次 P 条件评估，六步28次，均不含1次 E。 | 发布配置仍为六步。步数结论限于这一 checkpoint、硬件和已测强度。 | [R6 latent 推理结果](../system/optimization/3060_R6_LATENT_RESULTS.md)、[推理性能数据](../performance/r6_latent/paired_inference_results.json) |
| 推理部署优化是否通过质量门？ | 3060 同轮纯 PyTorch 优化的 E→P B1/B2/B4 加速约1.68×/1.90×/1.77×，16臂×750质量门通过；A0 TRT FP16六档通过。Fast-5 严格复核仅部分档通过，全谱 CFG 学生有档位损失。 | 采用质量门通过的优化项；速度必须附硬件、batch、I/O 与稳态边界。未验收的 Full TRT 不列为现行生产。 | [整体报告部署审计](../system/OVERALL_REPORT.md)、[profile 汇总](../performance/data/3060_profile_summary.json)、[蒸馏汇总](../performance/data/3060_distillation_summary.json) |
| 开放域参考迁移、外部泛化与新域适配如何？ | V36/V37 One-shot及Artist/Movement-OOD评测显示实例跟随并有等内容代价。R3完成fresh Artist-Holdout-750：750跨风格任务、150源、38画家、15臂及required stages全部完成。此新合同为独立重建，不是历史spec逐字节复现。fresh F1中 P 相对StyleGallery同内容目标Top-1 +10.24pp [6.81,13.44]，DINO-S +.00231 CI跨零，LPIPS −.01783 [−.02770,−.00807]；One-shot同参考内容处Inst-DINO-S −.08863、Inst-CSD −.09662，两CI均负。 | V36 P+A3仍是正式One-shot。闭集分类收益不能解释为实例笔触优势，也不能据此宣称山水泛化；当前山水代码修改尚无评测。 | [R3 F1完成报告](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json)、[S1审查](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md)、[V37结果](../one-shot/V37_RESULTS.md)、[整体报告](../system/OVERALL_REPORT.md) |

### 补充部件证据与限制

以下历史对照在多组件摘要中容易遗漏；它们是机制/配方证据，不构成跨协议排行榜，也不自动替代production：

- **四分支 CFG 教师**：当时蒸馏出的单分支学生在 `s=1.00/1.50` 的 Top-1 分别低 **3.17/7.83pp**。它否定该训练与压缩设置直接替代教师；不证明其他学生目标不可能恢复质量。[蒸馏结果](../system/optimization/DISTILLATION_RESULTS.md)
- **A0 encoder**：FP16 TRT 在6个预注册工作点通过质量非劣门；`enc20`剪枝为1 pass、4 reject、1 inconclusive，因此只采纳已过门的推理实现，不外推所有encoder压缩。[3060部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md) · [encoder蒸馏结果](../system/optimization/DISTILLATION_RESULTS.md)
- **K8 路由**：在已测matched-C比较中，连续417-D/1101-D实例条件的DINO-S比离散K8低约`.0128`。这是所测路由和数据合同，不代表所有连续条件路线。[V35最终证据](../system/final/04_EVIDENCE_AND_TUNING.md)
- **瓶颈注入分辨率**：所测训练中的更高分辨率Q64/32×32 adapter没有改善matched-C前沿。保留为该组adapter/训练预算的负结果，不作“更细条件一律无效”的泛化。[P-Core证据](../system/final/02_P_CORE.md)
- **P-Core SWD-off**：一条历史对照在五档的Top-1变化约`+.17,+.67,+1.83,+.17,−1.50pp`，训练约快30%；中间强度的内容/LPIPS多有利。它跨seed与trainer revision，故是候选证据，不是同seed等效性或正式配方替换。[SWD消融](../performance/swd_ablation/README.md)

历史横向审计的15项部件观察补录如下。它们来自不同模型版本、固定checkpoint干预、训练seed和协议，不形成共同排行榜；只按每行指定的证据范围解读。

| 部件 / 历史问题 | 可恢复观察 | 判读边界 |
|---|---|---|
| E目标草稿是否改变P起点 | P1固定44.54M P、噪声和调度，`s=1` source/chroma/E/E+A3 Top-1为10.17/17.17/66.17/69.00%；P9c source+A3 P-only为39.50%。 | 等DINO-C下保留A3时换E草稿仍+9.26至+16.86pp；固定旋钮有明显内容变化，不能外推到所有起点/权重。详见[消融结论](../ablation/conclusions.md)。 |
| A3解析起点是否有独立作用 | P1 `s=.85/1` 在E草稿上加A3的Top-1 +3.33/+2.83pp，DINO-S +.0089/+.0086；`tau0=0`时A3不起作用。 | A3为零learnable-parameter推理变换，固定工作点效应依起点而变；不证明A3=(1,1)唯一最优或是训练模块。 |
| Stiefel Q32抑制什么条件泄漏 | Raw/PCA/Whiten/Stiefel五类Gram probe为91.33/95.00/95.67/20.67%，机会水平20%；空间布局probe仍76.33%。 | 支持抑制所测二阶Gram信息，不表示移除全部风格信息；P3有seed混杂，P4共同seed只提供方向性复核。 |
| K8场景路由是否优于连续实例向量 | 已测matched-C比较中，连续417-D/1101-D实例条件DINO-S比离散K8低约.0128；生产采用K8。 | 限所测参考/训练合同。历史25臂的K1 class mean与style-vector零置读数见冻结矩阵，不能替代A2重聚类bank参照。 |
| 16×16 Y16/Q32瓶颈是否优于细粒度注入 | P仅在16×16瓶颈注入Y16/Q32；所测Q64/32×32 adapter没有改善matched-C前沿。 | 仅是已测adapter和预算的结果；推理零置、训练去除与更细adapter是不同问题。 |
| 四分支CFG能否由当前单分支学生替代 | 所测单分支蒸馏学生在`s=1/1.5`的Top-1分别低3.17/7.83pp，未过全谱替换门。 | 蒸馏同时改变训练目标与权重；不证明其他单分支目标不可能恢复质量。冻结1B/2B/3B推理分支不等于蒸馏实验。 |
| P容量扩张是否普遍有益 | C0→C2的22.29M→44.54M同配方强重绘`s=1.5` Top-1约76%→91.17%；R3 B3固定E+A3时`s=.85/1`扩容差仅+1.17/+2.67pp，后者无seed方差。 | 支持特定配方/强度点；不推导容量单调律或同参数共享架构失败。B3起点×容量细表在[历史消融结论](../ablation/conclusions.md)。 |
| E/P双核是否优于单一共享主干 | Unified58M与E+P在等DINO-C=.50时Top-1 55.63%/76.47%；`s=1.5`为74.67%/91.17%。 | 支持当前任务和监督下非对称分工；Unified58M未复刻E的1-NFE草稿监督，不是普遍单核否定。 |
| S10B decoder替换有何效应 | 固定P8 latent下S10B相对SD-VAE在`s=.85/1/1.5`的Top-1 +7.33/+12.17/+8.33pp，参数49.49M→10.66M。 | decoder替换同时改变多层；分类/重建指标有取舍，模块计时不是RGB端到端延时，也不单独识别Taylor剪枝因果。 |
| A0 encoder压缩可否采用 | A0 FP16 TRT六个预注册点过质量非劣门；enc20剪枝1 pass、4 reject、1 inconclusive；enc10未进正式Test750门。 | 仅采用已过门的推理实现；不外推全部encoder压缩路线。 |
| E RGB moments/GSS/GAN的训练效应 | R6.1 seed42、4090、Patch-SWD-off八臂中，Top-1平均主效应GAN +13.71pp、Moments +11.71pp、GSS −8.71pp；Q变化+.43964/+.31936/+.01718。 | 单seed且非生产SWD配置；主效应不是等内容或跨seed通用收益。 |
| P S10-SWD能否关闭 | 一条跨seed/trainer-revision SWD-off对照五档Top-1差约+.17/+.67/+1.83/+.17/−1.50pp，训练约快30%。 | 候选而非同seed等效或Production替换；SWD不在推理路径，不影响推理速度。 |
| 训练时长/LR/optimizer是否单调 | R6.1 18臂、144个Test750端点：P2500的`s=1` Top-1比P111高6pp、Q低.04499；P5000在Q/Top-1多项更差；E更长训练未一致提高Q。 | 单seed且EMA/强度依赖；无在线早停或“越久越好”结论。 |
| 3060 compile/TRT部署候选 | `compile_ps` E `lambda=.75`与P `s=.72`各自750任务过非劣门；A0 TRT六档通过。 | Full TRT未验收；不可把两点加速外推到所有强度/硬件或与decoder-only延时混报。 |
| 冻结V35 25臂基线覆盖 | 历史25/25臂各有同序Test750；14臂保留PNG/meta，11臂保留评分但原像素不可再核。C1/C2用eager/batch4，C3/C4续跑用compile/batch8。 | 这是覆盖/可复核等级，不是当前177臂完成度；旧像素缺失与后续PNG保留矩阵分开登记。完整历史逐臂数据见[冻结矩阵](data/3060_v35_ablation_full.json)。 |

2026-12-07时点的旧计划已被当前[A/B/C计划与进度](../ablation/plan.md)和[消融进度](../ablation/progress.md)取代。旧R6状态记录为：纯latent E的Huber×Haar 4/4训练臂、单训练seed、2条EMA轨迹及56份Test750评测，仍缺第二训练seed和独立RGB-loss问题；R6积分步数当时覆盖六个强度中的4步比较，`s=1.25`另测5步，三步未测且生产仍用六步。上述是旧状态快照，不是当前队列状态。

为保留历史审计页的组件级证据而不重复维护一份平行总表，下表将不同实验协议分开列示。指标、成本和当前判定仅对所列设置成立：

| 部件/问题 | 已测数字与对照 | 当前解释与限制 |
|---|---|---|
| E 草稿与 A3 起点 | P1 `s=1` source/chroma/E/E+A3 Top-1=`10.17/17.17/66.17/69.00%`；E相对chroma `+49.00pp`，source-cluster CI `[45.50,52.33]`；E+A3相对E `+2.83pp`。 | 固定4090 P、噪声/调度的指定起点实验；内容随起点变化。独立3060冻结矩阵和等内容P8/P9c插值见[消融结论](../ablation/conclusions.md)，不同权重不当作重复。错P/错草稿2×2按固定另一因素分别报告，不能把简单效应相加。 |
| Stiefel Q32 | Raw/PCA/Whiten/Stiefel 5类Gram probe `91.33/95.00/95.67/20.67%`；空间probe仍`76.33%`。P3跨seed混杂，P4共同seed第二次复核：`s=1` Top-1相对白化`+6.67pp`，CI `[+4.50,+8.83]`，但DINO-C低`.0302`、LPIPS高`.0123`。 | 支持抑制被测Gram统计及所测工作点的方向性质量变化；不代表完全删除风格信息或多个独立seed方差。 |
| K8场景路由 | 连续417-D/1101-D实例条件在matched-C下的DINO-S比已测离散K8低约`.0128`。 | 只说明本次参照/训练与匹配口径下K8候选；不是所有连续条件的全局排序。历史25臂K1/K8控制见[消融结论](../ablation/conclusions.md)。 |
| 16×16 Y16/Q32瓶颈 | P只在16×16瓶颈注入Y16和Q32；所测更高分辨率Q64/32×32 adapter未改善matched-C前沿。 | 限于已测训练和adapter，不能推出更细条件一般无效；历史25臂推理置零、训练移除和新A4等内容是不同问题。 |
| 四分支 CFG | 所测单分支蒸馏学生在`s=1/1.5` Top-1分别低`3.17/7.83pp`。 | 当前学生未通过全谱替换门；训练目标和权重同时改变，不是对所有单分支方法的结论。 |
| 22.29M→44.54M P容量 | 同配方扩容在`s=1.5`目标Top-1从约`76%`到`91.17%`；更高分辨率adapter未改善前沿。 | 支持该训练配方/强度点的扩容收益，不支持容量单调律或所有同参数共享结构失败。指定B3起点×容量四格见[消融结论](../ablation/conclusions.md)。 |
| E/P专门化 vs Unified58M | 已测Unified58M与E+P：同`C=.50` Top-1 `55.63%/76.47%`；`s=1.5` `74.67%/91.17%`。 | 支持本任务/监督中非对称分工；Unified58M未获得E的1-NFE显式草稿监督，因此不能反驳所有共享网络。 |
| S10B Decoder | 固定P8 latent下，S10B相对SD-VAE在`s=.85/1/1.5`目标Top-1 `+7.33/+12.17/+8.33pp`；49.49M→10.66M。 | decoder替换会同时改多层；质量/重建指标有取舍，模块计时不是RGB端到端速度；不可把效应单归因剪枝。详见[Decoder谱系](../method/SPECTRAL_DECODER.md)。 |
| A0 Encoder与推理优化 | A0 TRT FP16六档通过质量非劣门；enc20为1 pass、4 reject、1 inconclusive。 | 仅接纳已过门的推理实现；enc20结论限于该剪枝候选，不外推所有encoder压缩。[部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md) · [蒸馏结果](../system/optimization/DISTILLATION_RESULTS.md) |
| E RGB Moments/GSS/GAN | R6.1 RTX4090、seed42、Patch-SWD-off的E八臂析因；Top-1主效应GAN `+13.71pp`、Moments `+11.71pp`、GSS `−8.71pp`；Q变化`+.43964/+.31936/+.01718`。 | 单seed且SWD-off；Production E仍启用SWD。主效应不是等内容或跨seed通用收益。[R6.1八臂](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| P S10-SWD-off | R6.0一臂在五个强度Top-1差约`+.17,+.67,+1.83,+.17,−1.50pp`，训练约快30%。 | 与现存SWD-on跨seed/trainer revision比较；是候选，不是已证等效或Production替换。[SWD消融](../performance/swd_ablation/README.md) |
| 训练长度/LR/optimizer | R6.1 18臂、144个Test750 endpoints；P2500的`s=1` Top-1比P111高6pp但Q低`.04499`；P5000在Q/Top-1更差，E长训未一致提高Q。 | 单seed、EMA/强度依赖，不能建立单一停止规则或“越久越好”结论。[R6.1结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| 3060 compile/TRT | `compile_ps`的E `λ=.75`与P `s=.72`各自完整750任务通过非劣门；A0 TRT FP16另有六档通过。 | 端点/硬件/加载成本不同，Full TRT未验收；不能将两点或decoder-only倍率外推全谱。[3060部署](../system/optimization/3060_DEPLOYMENT_RESULT.md) |

2026-12-07历史审计页曾将下一阶段列作“新A1–A5全量队列已启动、B/C/三seed未运行”等快照计划。该队列状态已过期，不能作为当前执行状态；权威状态以[消融进度](../ablation/progress.md)及本工作区当前日期的受控报告为准。表中实验行的协议与限制保留，旧roadmap不再作现行指令。

历史执行判据已收敛为持续有效的复现合同，而非旧A/B/C执行roadmap：新训练臂固定step-zero/init和RNG、数据索引/顺序、noise、teacher/cache身份、optimizer/WD、effective batch、updates、EMA、S10、task顺序和referee版本；改变多个因素不得把单臂差值相加。质量验收分报Cross600主指标及Same150恒等控制，按150 source cluster做配对bootstrap并说明它不代替训练seed方差；关键对照含wrong-target，至少两个训练seed或明确单seed，训练时长、显存、NFE与推理时延分开。Test750已用于开发选择，不能称blind holdout。详见[评价协议](EVALUATION_PROTOCOL.md)与[消融结论](../ablation/conclusions.md)。

旧25臂任务的chunk数是该历史运行的manifest合同，不是新队列计划：C1=6臂（E full/no-Q32/no-C64与P强度锚点）、C2=5个新起点臂并复用C1 E+A3、C3=7个原型/结构推理干预臂、C4=7个CFG组合臂，合计25臂/18个独立冻结权重任务+共享控制的具体定义以[旧25臂manifest](data/3060_v35_ablation_full.json)为准。旧报告所述B/C/三seed待做是2026-12-07快照；当前状态只看[消融progress](../ablation/progress.md)。


## 指标与工作点核对

- 固定 44M P 在 s=1.00 换完整起点得到 +58.50 pp，等 DINO-C=.61 得 +35.62 pp [32.20, 38.76]。部署消融 25/25 臂已核对同序 Test750，覆盖起点、原型、瓶颈条件和引导。 [消融汇总](../ablation/conclusions.md)
- 当前闭集生产质量表按 Test750 的 Cross600 主读数、Same150 恒等控制分列，S10/S10B 为统一解码器。V35 s=1.00 的 Cross600 DINO-C/S/目标 Top-1 为 .5502/.5597/69.67%；s=1.50 为 .3435/.5919/91.17%。强度改变对应不同工作点，不能将分类率的提高写成所有质量维度同时提升。
- `docs/performance/MASTER_LEDGER.md` 是 V6–V21 历史汇总，正文存在旧快照、协议混合和后来被修订的叙述。本文仅把其可与原报告对应的数字当历史线索，不把它当现行主榜。
- 2026-11-29 的 R3 证据账本先冻结 test750 开发集机制复核，随后 2026-11-30 的 `REVIEW_S1.md` 与 `evidence/f1_final_report.json` 完成了 fresh Artist-Holdout-750 的 15 臂统一评分及 30 组 source/artist 配对。旧历史 F1 spec 字节无法复原，但 fresh F1 样本身份、hash、逐任务合同和报告目前可核；较早 R3 JSON 内 `f1_status=running` 属于快照时点，不代表最终状态。
- 全量现行 Pareto 由 [metrics.csv](../performance/metrics.csv)、[协议与分组说明](../performance/pareto.md) 及 [统一绘图器](../performance/plot_cleave_pareto.py)维护。R6 子图、One-shot、Holdout、固定强度和插值工作点须各自标识，不合并为一个排序。

## 尚未补齐的审计证据

历史目录仅随 Git 提供部分子树；当前工作树未分发大量旧版本逐臂报告、原始 JSON 与 checkpoint。已有记录列出的缺项包括 `historical/v8–v35` 多版本报告、`historical/v28/qwen_turbo_cross600_summary.json`、`historical/exp1123/04_SURVEY_FOLLOWUP.md` 和 `historical/v35/data/p8_final_report.json` / `p9_paper_audit_report.json`。对这些路线，本台账引用仍在的 `historical/early-research/1111/weave/` 与 `historical/operations/1130clean/` 考古摘要作为二级证据；逐链接状态见[历史链接收束审计](../engineering/data/historical_link_closure_20261208.json)，不声称逐 checkpoint 或逐任务重新审计。Git 历史记录不能替代当前文件内容核验。历史训练微批、随机种子、计时口径和评测协议缺失时不作回填。当前工作区已核实 V18/V19、V22 clean teacher pool 与 Pool C 存在；仍缺的 V20 core KNN bank 限制上游缓存重建，最终 EMA 也不能恢复原 optimizer/RNG 轨迹。文件存在和训练入口 `--check` 通过不等于已从头重训复现。资产现状见[当前资产清单](../reproduction/ASSET_MANIFEST.md)，清理历史见[清理报告](../../cleanup.md)。
