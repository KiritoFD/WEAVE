# CLEAVE / WEAVE 实验台账

> **R6.3历史状态快照（2026-12-08）**：计划文件含2026-12-04执行增补；此处不作为当前运行状态或HELIOS交付门槛。早停材料按各自证据等级保留为研究记录。

> **先读摘要：** 当前采用结论、主要正/负结果、未验收线和文档路径见[实验总括与索引](EXPERIMENT_OVERVIEW.md)。本页是科学问题详细台账，不是实时运行面板。

本台账按照研究问题而非迭代编号组织，并将版本号保留为实验标识。每个阶段只摘要最能改变方法判断的实验。指标不能跨协议直接排序。早期报告的 all-750、600/150、Quick200、V9 双域 60 任务，以及后期 Test750 的 Cross600 / Same150 是不同口径。

权威的规范化实验、训练run和评估工作点分别见[研究索引](data/research_experiments.json)、[训练run引用表](data/research_run_index.csv)、[评估工作点表](data/research_eval_index.csv)及[来源覆盖表](data/research_source_coverage.csv)。原始175106行来源总账仍见[运行总账与清理记录](WEAVE_RUNS_INVENTORY_20261209.md)。旧[experiment_index.json](data/experiment_index.json)仅保留20个示例，作向后兼容/导航，不能用于实验覆盖计数。历史证据优先看原报告或逐任务结果；现行模型及随机初始化配方以[唯一训练合同](../training/V35_PRODUCTION.md)、权重身份以[采纳记录](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准。

## 2026-12-14现行采用与路线处置

- **现行模型：**仅采用 E00 + P11 HELIOS。E00 λ 控制高内容路径；强风格路径为 E→A3→P11→S10B。scratch 配方从随机初始化训练，不以最终权重、EMA 或历史 resume 初始化。
- **P 推理：**K1 是采纳 K8 prototypes 的算术均值；推理使用两分支 2B、六步 DPM-2M。冻结配置给出 `s=.75,.80,.85,.90,.95,1.00,1.10,1.25` 八个工作点；I09 是 `s=.90` 单点，不可替代整组调度。E 论文 λ 点为 `.30,.40,.50,.75,.90,1.00`。
- **P3/P4 与早停：**P3/P4 是形成采纳推理旋钮和 P11 选择的历史候选/扫描证据，不是独立生产模型或全新训练配方。R6.1/R6.3 早停/trajectory 分析仅按其已测单轨迹和研究限制解释；不要求恢复 optimizer/EMA/resume，也不作为本次验收门槛。
- **Holdout 与 VLM：**Test750 是已参与开发的闭集协议；独立 Artist-Holdout 画家有训练重叠，按 work-disjoint 协议表述。VLM 小样本评审只作补充感知证据，不能替代固定 Test750 的逐任务分数或改变排名。
- **新域与独立项目：**R5-WikiArt/P2A、ShanShui、One-shot 与 Artist/Movement-Holdout 均按各自数据/协议保留为独立研究证据，不替代当前闭集 E00/P11，也不扩大本次训练或资产闭包。

## 证据和状态约定

`adopted` 表示当前生产或正式研究协议已采用，`candidate` 表示证据支持继续考察但未完成全套验收，`rejected` 表示指定假设、训练配方或具体实现未过其门槛，`incomplete` 表示未执行、被中断或缺少必要的完整证据。拒绝只针对所测路线和条件，不外推为一般定理。

质量结果应注明任务集、指标、强度、解码器及权重类型。参数量、纯训练时间、阶段墙钟、峰值显存和推理 NFE 分开记录。置信区间若按源图配对 bootstrap 计算，只表示固定 checkpoint 下的任务抽样不确定性，不代替训练种子方差。

## 证据范围、唯一实体与覆盖状态

规范化索引为专题考古实体，不是自动把每一来源JSON或指标行提升为实验。训练run身份依据唯一训练过程、初始状态、seed、配置/源码及状态证据；同一run的arm、EMA、checkpoint另行链接。推理干预不计为新训练run。评估点由checkpoint/system、protocol、dataset/task ids、strength/solver/decoder/referee组成；同权重跨强度是多个工作点，一个任务表的重复summary不重复计数。每项来源保留path及pointer/行号，并注明primary/report/register/code等级。缺失身份或文件当前不可访问标为partial/unknown；忽略路径快照与Git HEAD需分开。

[Source inventory](data/source_inventory.csv)列举本工作树受限范围的源路径及HEAD状态，专题标签为调度用途，不是实验分类；[coverage表](data/research_source_coverage.csv)报告JSON提取层和专题映射覆盖，两种单位不同。当前需要优先解决的缺口：早期V4–V11原始run报告多缺失，数值是本地二手摘要；V15–V18有评估JSON但训练seed/config/checkpoint链不全；部分V35唯一原始报告在冻结或忽略的run/archive路径；R5-WikiArt/P2A资产包仍未完整拉回；若干ShanShui配置不在记录HEAD，主分片用冻结前读到的报告、需显式标为工作树/注册表来源，不得写成Git可复现。

## 2026-12-08部件消融增补（历史验收记录）

该日期快照记录新冻结A矩阵177/177、132,750条评分以及A4等内容/A5交互统计验收；旧batch96 seed42的B1四格40点和B2三变体30点共52,500条同序Test750评分。两组均为一个训练seed的任务源簇区间，不能替代三seed方差。原文所述E21/P12队列状态是2026-12-08快照，不代表当前GPU进程状态；当前实验完成度以各评测证据及独立progress报告标注日期为准，不以旧“RUNNING”字样宣称在跑。[完整指标](../ablation/metrics.md) · [结论与配对区间](../ablation/conclusions.md) · [消融状态时间线](../ablation/progress.md)。下文20项机器索引是代表性历史研究，不冒充当前全量矩阵。

## 实验身份、来源等级与重复计数

权威机读索引区分专题family、run reference、checkpoint/EMA reference和eval workpoint，不把表格行数相加成实验数。**70个curated family bundle不是70个唯一科研实验；213条run reference不是213个unique训练run。**activity分层有76条unknown、75条reported training attributes、44条unverified training context、13条inference/measurement、5条failed/planned。170条符合口径的非推理、非failed/planned references缺seed或初始化；unique训练过程仍未知。69条checkpoint reference按路径/step/type收束：47条无路径、15条只在旧4090 inventory snapshot出现、3条未在该snapshot、2条本地文件、1条external/frozen、1条manifest而非权重；snapshot出现不表示当前仍在。367条eval references不是367个独立task或evaluator合同。源文件行/pointer、EMA、strength和重复summary不生成额外训练run。详见[规范化索引说明](data/research_index.json)与子表。

早期版本的存储/审计/消融页已将可恢复的独有结论迁到[12-10权威收尾/历史基线](WEAVE_CLEANUP_PROGRESS_20261210.md)、[消融结论](../ablation/conclusions.md)、[本台账](EXPERIMENT_LEDGER.md#补充部件证据与限制)与对应方法页。**2026-12-05历史交付核验的42份活动文档/315链接范围，不是当前全仓验收；旧25臂队列和批处理说明是2026-12-07历史状态，不是当前队列参数。**旧审计路径可由Git恢复，但不再作为活动入口。生产与候选结论都不从过期roadmap继承。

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
| 不对称 E/P 双核如何分担任务？ | R4.1 78 项队列含复用/缺口，结论为局部工作点改善但没有全谱支配旧 V35。其双核强风格 s=1.5 Top-1 91%，续训 E+P 候选87%，内容/LPIPS有改善而识别下降。V35 固定 P 起点干预中 s=.85 raw-source/正确条件 Top-1 2.50%、E+A3 草稿55.00%。E 11.13M、P 44.54M。 | 当前采用 E00-only 高内容路径与 E00→A3→P11 强风格路径；这不推广为所有单核架构都不可行。 | [R4.1结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3证据账本](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md) |
| E 草稿和 A3 解析重构是否改变 P 起点？ | A3 不引入参数，以亮度与色度统计重构草稿。R3账本报告其在对应V34实验、匹配内容C=.50/.61/.70下 DINO-S 分别约+.0104/.0107/.0090。V35评测中 E+A3 输入同一冻结P后，s=.85 Top-1 55.00% 相对仅E草稿 51.67%。 | A3 已是生产接口；定点结果支持当前配置，V34等内容结果和V35固定强度结果分开报告。 | [V35实际端点](../../runs/v35_final/p9_paper_audit_report.json)、[R3机制审查](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)、[系统复现接口](../system/final/03_SYSTEM_AND_REPRODUCTION.md) |
| Pool C、模型容量和训练长度如何改变编辑前沿？ | V28/V29将自配对流扩展为teacher pool与Pool C端点组合；冻结新域“R5-WikiArt”是不同数据/配置/run namespace；V29多臂3500步的目标Top-1高于各自5000步观测值，例如P2b s100 71.17%→66.83%、P3 72.67%→67.17%、P4 75.50%→70.83%。V34同配方扩容22.29M→44.54M使 s150 Top-1 从约76%升至91.17%。R6.1另有独立2000/2500/2800/3500/4000/5000步和密集单轨迹测量，曲线非单调。 | 单组时长和扩容结论限于特定模型/训练轨迹；尚未证明 Pool C比例的训练seed级独立因果。密集 P111 轨迹只支持候选区间，不能当在线早停。 | [V28–V35考古](../archive/historical/operations/1130clean/01_WEAVE_experiment_archaeology.md)、[R6.1完整结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[V35训练证据](../system/final/04_EVIDENCE_AND_TUNING.md) |
| 旧R5 scratch search（非R5-WikiArt）学习率、β₁、loss 和 EMA 扫描是否产生新生产配方？ | R4.1的完整分析在339份full750逐任务评测中报告多个指标权衡，队列 `COMPLETE_WITH_GAPS`，没有变体全谱超越原版。R5中E01在λ=1 Top-1 +4.17pp [1.50,6.83]且LPIPS−.0033，低档无同向收益；E02在λ=.75 Top-1 +4.83pp但DINO-C−.0131、LPIPS+.0160。P04 0.5× LR在s=1.5 Top-1 +12pp伴随DINO-C−.0222、LPIPS+.0075。 | R5 E01/P04保留为各自强度取向的候选，未进入生产。不同EMA权重并非训练seed复现；R6.1有自己的独立合同，不覆盖旧单seed结果。 | [R4.1](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R5训练成本](../system/optimization/training/R5_TRAINING_COST.md) |
| 剪枝 Decoder 是压缩还是质量机制？ | S10 结构剪枝与真实 RGB L1/LPIPS 恢复将 decoder 从49.49M减至10.66M。V35固定 latent/schedule下，P s=.85时S10B相对SD-VAE的目标Top-1 +7.33pp，DINO-C −.01477、DINO-S +.00786、LPIPS −.00252，源图聚类 CI 均见汇总；s=1.00的目标Top-1差+12.17pp。 | S10为统一研究解码协议，具有明确指标取舍，不能称所有维度占优。 | [Decoder训练与复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3固定latent审计](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/05_3060_S3_4H.md)。原 historical/v6 评分路径不在当前 checkout，因此训练早期细节按当前交接文档和R3复核为准。 |
| E-Core 是否可删像素监督或分布约束？ | R6 3060 纯 latent 四臂不计算 RGB moments、GSS、GAN，λ=.75 的 E-only Cross600 Top-1 约 26.25–28.83%，错目标 2.50–3.67%；固定 P 接 E 草稿为 42.75–45.83%。这证明 latent 目标有条件响应，但不能识别 RGB 监督各自贡献。R6.1 E 消融显示 GAN-only 的 Q 高于完整臂但 Top-1 低，Moments+GAN 在识别率上有利。 | 尚无 E-Core RGB loss 全面可删的证据。R6.1 E 臂单 seed、固定 Test750。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md)、[R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| P-Core 训练能否去掉昂贵的 S10 SWD？ | 单个 R6.0 No-SWD 3500 步臂在匹配 P8 Final Schedule 上，与现存 P8 SWD-on checkpoint 配对。五档 Top-1 变化约 +0.17、+0.67、+1.83、+0.17、−1.50pp；内容/LPIPS 多数有利，风格 DINO 差异较小。比较跨种子和 trainer revision。 | P SWD-off 是强候选，非独立种子等效或正式替换。SWD 不在推理路径，不影响推理速度。 | [SWD 消融报告](../performance/swd_ablation/README.md)、[配对分析](../performance/swd_ablation/analysis.json) |
| 训练时长、batch、优化器与 EMA 如何影响质量？ | R6.1 完成18臂、56,700 updates、144个Test750端点评测。P2500 比 P111 的 s=1 Top-1 +6pp、Q −.045；P5000 在 s=1 的 Q、Top-1、LPIPS 均差于 P111。E 更长训练提高 Top-1 但不一致提高 Q。B256 micro 比 B128 micro 吞吐约 +0.31%，显存增加约10.06 GiB。 | 训练峰值随质量指标和强度改变，不支持“越久越好”或一个指标决定全谱选点。EMA/online 不是独立种子。 | [R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[兼容样例索引](data/experiment_index.json) |
| EMA、Online 与内部早停信号能否替代固定周期选择？ | R4/R5的EMA β与ramp评价主要在固定训练轨迹内比较权重；它们不是独立训练重复。R6.1 P111密集fixed_996曲线在已测点 s=.85 Q峰为2800步、s=1 Q峰3200步、Top-1峰约1900步。CPU probe仅一条轨迹，且草稿、τ₀、引导和主评测不匹配，2800步 SHA 未验证。 | 这些轨迹仅作历史候选证据；没有跨seed前瞻验证来支持早停策略。本次从头训练配方不依赖历史轨迹、optimizer 或 resume。 | [R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R6.1结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[R6.1早停分析](../performance/data/r6_1_early_stop_analysis_20261203.json)、[R6.3计划](../archive/historical/experiments/r6_3/CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md) |
| P-Core 能否仅用 latent Flow Matching 训练？ | R6 在3060上做四臂、共享初始化/数据/随机流的 2,800 update Huber×Haar 因子对照。Haar .20→.40 在 λ=.75 令 Cross Top-1 +2pp，同时 DINO-C −.02279、LPIPS +.02616。 | 纯 latent 路径对目标条件有响应，但强度增益伴随内容成本。R6 主结果是 E-only 与固定 P 诊断，并未证明它可替代生产 P。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md) |
| 积分步数、CFG 与实时推理如何折中？ | 固定 V35 权重的 R6 3060 配对 Test750 对照中，四步在6档中5档通过预设非劣门，1.25档未过 Same150 门；五步补测后通过。四步每图20次 P 条件评估，六步28次，均不含1次 E。 | 发布配置仍为六步。步数结论限于这一 checkpoint、硬件和已测强度。 | [R6 latent 推理结果](../system/optimization/3060_R6_LATENT_RESULTS.md)、[推理性能数据](../performance/r6_latent/paired_inference_results.json) |
| 推理部署优化是否通过质量门？ | 3060 同轮纯 PyTorch 优化的 E→P B1/B2/B4 加速约1.68×/1.90×/1.77×，16臂×750质量门通过；A0 TRT FP16六档通过。Fast-5 严格复核仅部分档通过，全谱 CFG 学生有档位损失。 | 采用质量门通过的优化项；速度必须附硬件、batch、I/O 与稳态边界。未验收的 Full TRT 不列为现行生产。 | [整体报告部署审计](../system/OVERALL_REPORT.md)、[profile 汇总](../performance/data/3060_profile_summary.json)、[蒸馏汇总](../performance/data/3060_distillation_summary.json) |
| 开放域参考迁移、外部泛化与新域适配如何？ | V36/V37 One-shot及Artist/Movement-OOD评测显示实例跟随并有等内容代价。R3完成fresh Artist-Holdout-750：750跨风格任务、150源、38画家、15臂及required stages全部完成。此新合同为独立重建，不是历史spec逐字节复现。fresh F1中 P 相对StyleGallery同内容目标Top-1 +10.24pp [6.81,13.44]，DINO-S +.00231 CI跨零，LPIPS −.01783 [−.02770,−.00807]；One-shot同参考内容处Inst-DINO-S −.08863、Inst-CSD −.09662，两CI均负。 | V36 P+A3仍是正式One-shot。闭集分类收益不能解释为实例笔触优势，也不能据此宣称山水泛化；当前山水代码修改尚无评测。 | [R3 F1完成报告](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json)、[S1审查](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md)、[V37结果](../one-shot/V37_RESULTS.md)、[整体报告](../system/OVERALL_REPORT.md) |

### 补充部件证据与限制

不同阶段的组件观察不构成共同排行榜，每行仅支持对应对照。

| 部件 / 历史问题 | 可恢复观察 | 判读边界 |
|---|---|---|
| E目标草稿是否改变P起点 | P1固定44.54M P、噪声和调度，`s=1` source/chroma/E/E+A3 Top-1为10.17/17.17/66.17/69.00%；P9c source+A3 P-only为39.50%。E相对chroma +49.00pp，源簇CI[45.50,52.33]；正确草稿/错误P为53.00%，错误草稿/正确P为3.67%，双正确69.00%。 | 等DINO-C下保留A3时换E草稿仍+9.26至+16.86pp；固定旋钮有明显内容变化，不能外推到所有起点/权重。详见[消融结论](../ablation/conclusions.md)。 |
| A3解析起点是否有独立作用 | P1 `s=.85/1` 在E草稿上加A3的Top-1 +3.33/+2.83pp，DINO-S +.0089/+.0086；`tau0=0`时A3不起作用。 | A3为零learnable-parameter推理变换，固定工作点效应依起点而变；不证明A3=(1,1)唯一最优或是训练模块。 |
| Stiefel Q32抑制什么条件泄漏 | Raw/PCA/Whiten/Stiefel五类Gram probe为91.33/95.00/95.67/20.67%，机会水平20%；空间布局probe仍76.33%。 | 支持抑制所测二阶Gram信息，不表示移除全部风格信息；P3有seed混杂，P4共同seed20262134：s=1 Stiefel相对白化Top-1 +6.67pp [4.50,8.83]，DINO-C−.0302、LPIPS+.0123；不是多seed方差。 |
| K8场景路由是否优于连续实例向量 | 已测matched-C比较中，连续417-D/1101-D实例条件DINO-S比离散K8低约.0128；生产采用K8。 | 限所测参考/训练合同。冻结25臂K1在s=1.5比K8 Top-1 +5.67pp [3.50,8.00]，DINO-C−.02279、DINO-S+.03112、LPIPS+.01242；不能替代A2重聚类bank参照。 |
| 16×16 Y16/Q32瓶颈是否优于细粒度注入 | P仅在16×16瓶颈注入Y16/Q32；所测Q64/32×32 adapter没有改善matched-C前沿。 | 冻结s=1去Q32使Top-1 +11pp而DINO-C .5555→.4203；训练adapter、推理零置与训练移除是不同问题。 |
| 四分支CFG能否由当前单分支学生替代 | 所测单分支蒸馏学生在`s=1/1.5`的Top-1分别低3.17/7.83pp，未过全谱替换门。 | 蒸馏同时改变训练目标与权重；不证明其他单分支目标不可能恢复质量。冻结1B/2B/3B推理分支不等于蒸馏实验。 |
| P容量扩张是否普遍有益 | C0→C2的22.29M→44.54M同配方强重绘`s=1.5` Top-1约76%→91.17%；R3 B3固定E+A3时`s=.85/1`扩容差仅+1.17/+2.67pp，后者无seed方差。 | 支持特定配方/强度点；不推导容量单调律或同参数共享架构失败。B3起点×容量细表在[历史消融结论](../ablation/conclusions.md)。 |
| E/P双核是否优于单一共享主干 | Unified58M与E+P在等DINO-C=.50时Top-1 55.63%/76.47%；`s=1.5`为74.67%/91.17%。 | 支持当前任务和监督下非对称分工；Unified58M未复刻E的1-NFE草稿监督，不是普遍单核否定。 |
| S10B decoder替换有何效应 | 固定P8 latent下S10B相对SD-VAE在`s=.85/1/1.5`的Top-1 +7.33/+12.17/+8.33pp，s=.85的DINO-C−.01477、DINO-S+.00786、LPIPS−.00252；s=1各维数值与CI见[系统完整评测](../system/OVERALL_REPORT.md)；参数49.49M→10.66M。 | decoder替换同时改变多层；分类/重建指标有取舍，模块计时不是RGB端到端延时，也不单独识别Taylor剪枝因果。 |
| A0 encoder压缩可否采用 | A0 FP16 TRT六个预注册点过质量非劣门；enc20剪枝1 pass、4 reject、1 inconclusive；enc10训练侧128图decoded MAE 3.222，劣于enc20 2.682，未进正式Test750门。 | 仅采用已过门的推理实现；不外推全部encoder压缩路线。 |
| E RGB moments/GSS/GAN的训练效应 | R6.1 seed42、4090、Patch-SWD-off八臂中，Top-1平均主效应GAN +13.71pp、Moments +11.71pp、GSS −8.71pp；Q变化+.43964/+.31936/+.01718。 | 单seed且非生产SWD配置；主效应不是等内容或跨seed通用收益。 |
| P S10-SWD能否关闭 | 一条跨seed/trainer-revision SWD-off对照五档Top-1差约+.17/+.67/+1.83/+.17/−1.50pp，训练约快30%。 | 候选而非同seed等效或Production替换；SWD不在推理路径，不影响推理速度。 |
| 训练时长/LR/optimizer是否单调 | R6.1 18臂、144个Test750端点：P2500的`s=1` Top-1比P111高6pp、Q低.04499；P5000在Q/Top-1多项更差；E更长训练未一致提高Q。 | 单seed且EMA/强度依赖；无在线早停或“越久越好”结论。 |
| 3060 compile/TRT部署候选 | `compile_ps` E `lambda=.75`与P `s=.72`各自750任务过非劣门；A0 TRT六档通过。 | Full TRT未验收；不可把两点加速外推到所有强度/硬件或与decoder-only延时混报。 |
| 冻结V35 25臂基线覆盖 | 历史25/25臂各有同序Test750；14臂保留PNG/meta，11臂保留评分但原像素不可再核。C1/C2用eager/batch4，C3/C4续跑用compile/batch8。 | 这是覆盖/可复核等级，不是当前177臂完成度；旧像素缺失与后续PNG保留矩阵分开登记。完整历史逐臂数据见[冻结矩阵](data/3060_v35_ablation_full.json)。 |

组件证据按原协议、checkpoint和训练seed解读。对应实现/统计见[P1/P3/P4证据](../system/final/04_EVIDENCE_AND_TUNING.md)、[P-Core](../system/final/02_P_CORE.md)、[CFG与encoder蒸馏](../system/optimization/DISTILLATION_RESULTS.md)、[SWD消融](../performance/swd_ablation/README.md)、[R6.1](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[Decoder](../method/SPECTRAL_DECODER.md)、[3060部署](../system/optimization/3060_DEPLOYMENT_RESULT.md)。

## 历史复现合同与队列边界

2026-12-07的A1–A5与B/C队列状态已过期，当前状态只看[消融进度](../ablation/progress.md)。新训练对照需固定初始化/RNG、数据顺序、noise、teacher/cache、optimizer/WD、effective batch、updates、EMA、S10、task顺序与referee；多因素差值不能简单相加。分报Cross600与Same150，150源簇bootstrap不能代替训练seed方差；训练时长、显存、NFE与推理时延分列。Test750已参与开发选择，不称blind holdout。见[评价协议](EVALUATION_PROTOCOL.md)。

历史25臂chunk为C1=6臂、C2=5个新起点并复用C1 E+A3、C3=7个原型/结构干预、C4=7个CFG组合；25臂映射18个冻结权重任务与共享控制，精确定义见[历史manifest](data/3060_v35_ablation_full.json)。

#### 补充边界与协议覆盖

冻结25臂历史评测共25/25 arm、每臂同序750任务。14/25臂仍有PNG/meta；其余11臂只保留评分，原像素不能再核。C1/C2生成用eager/batch4，C3/C4续跑用compile/batch8；25个arm映射为18个独立冻结权重任务及共享控制，跨chunk比较必须披露执行合同不同。[冻结矩阵完整指标](../exp/data/3060_v35_ablation_full.json)

P8/P9c等内容统计从22份同序Test750历史评分计算；每次对150源图簇配对重采样2000次，重新算曲线并在共同实测覆盖内插值，不是独立盲测或训练seed CI。等DINO-C=.50/.61/.70时，保留完整A3后换E草稿的Top-1变化为+9.26 [7.07,11.62]/+11.33 [8.73,13.88]/+16.86 [13.61,19.78] pp；完整起点相对raw分别+33.84 [30.93,36.86]/+35.62 [32.20,38.76]/+37.39 [33.53,40.87] pp。无E时完整A3边际变化约+20.53至+24.57 pp，说明A3效果依赖起点。P8/P9c在s=1的Top-1为69.67%，冻结部署25臂为68.50%；P1的raw色度-only不同于完整A3，均作为独立权重/管线记录，不视为复现误差。另一固定草稿/P条件比较中，A3在`s=.85/1`的Top-1增益为+3.33/+2.83pp，DINO-S为+.0089/+.0086；`tau0=0`时解析A3不改变起点。统计及原始值见[等内容JSON](data/p9_anchor_equal_content.json)、[复算脚本](../../src/research_assets/audit_p9_anchor.py)及[消融结论](../ablation/conclusions.md)。

R6.1单seed42纯latent E四臂×2,800 updates共有2条EMA轨迹、56份Test750评测；仍缺第二训练seed及独立RGB-loss归因。另一有效batch固定256的microbatch单因素对照及其成本与传输测量限制，见[R6.1完整结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)。

历史R6积分器比较覆盖六档中的4步，s=1.25另测5步、3步未测；四步实测每图20次P条件等价评估，六步28次（均不含E的1次调用），发布仍为六步。详见[R6 latent结果](../system/optimization/3060_R6_LATENT_RESULTS.md)。该记录是历史覆盖，不代表当前运行状态。

#### 起点析因与R6工程口径交叉核对

P1固定44M P、noise和schedule时，正确E+A3起点相对source为+58.50 pp [54.83,62.00] at s=1；s=.85为+53.00 [48.67,57.33] pp。P1错P/错草稿2×2对照和作用条件见前面组件主表及[P1规格](../system/final/04_EVIDENCE_AND_TUNING.md)；按另一因素固定分别解读，不相加简单效应。这些属于固定起点机制实验，不是matched-content质量优势。[P1与P9结论](../system/final/04_EVIDENCE_AND_TUNING.md)

R3 B3容量×起点为8臂×750，固定E+A3时22.29M→44.54M扩容在s=.85/s=1的Top-1只增1.17/2.67 pp；起点作用则为+53.00/+58.50 pp（各自源簇CI见[历史B3测量](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b3_measurements.md)及[效应表](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b3_effects_existing.json)）。s=.85四项容量×起点交互区间跨零；不推导容量单调或共享主干普遍失败。

3060历史旧25臂infra用RawWriter `.pt`批次（约563 MB/臂、189文件），后来路径转为直接PNG及pixel SHA meta；旧25臂独立版本的micro/计时不可外推到当前177臂。历史referee 128-task切片micro16耗210.112秒、micro32耗89.1秒（约2.36×，限定在该切片）；新infra三个P臂的750张生成时间481.4/393.1/665.2秒，首个新PNG完整P臂420秒含首次compile，第二个稳态318.3秒。此处改动对生成端不声称变快，确定收益是评测micro增大及评测后不长期保留PNG。实现/合同指针原在已删除章节，可查源提交`630a3ff8`和`src/eval/ablation_v35_contrib.py`、`src/utils/raw_io.py`；旧矩阵的精确配置差异只限25臂历史。
## 指标与工作点核对

- 固定 44M P 在 s=1.00 换完整起点得到 +58.50 pp，等 DINO-C=.61 得 +35.62 pp [32.20, 38.76]。部署消融 25/25 臂已核对同序 Test750，覆盖起点、原型、瓶颈条件和引导。 [消融汇总](../ablation/conclusions.md)
- 现行 HELIOS 结果见[性能入口](../performance/README.md)：P11 `s=.90` 的 All750 BSS .6734、All750 Top-1 84.00%（Cross600 80.67%、Same150 97.33%）；`s=1.25` All750 Top-1 92.40%，All750 DINO-C 降至 .4045、LPIPS 增至 .6544。旧 V35 C2 读数保留为历史对照，不是现行生产表。对 C、DINO-S、CSD Top-1 分别以 `.8×Cross600 + .2×Same150` 得到 All750，再计算一次 BSS。
- `docs/performance/MASTER_LEDGER.md` 是 V6–V21 历史汇总，正文存在旧快照、协议混合和后来被修订的叙述。本文仅把其可与原报告对应的数字当历史线索，不把它当现行主榜。
- 2026-11-29 的 R3 证据账本先冻结 test750 开发集机制复核，随后 2026-11-30 的 `REVIEW_S1.md` 与 `evidence/f1_final_report.json` 完成了 fresh Artist-Holdout-750 的 15 臂统一评分及 30 组 source/artist 配对。旧历史 F1 spec 字节无法复原，但 fresh F1 样本身份、hash、逐任务合同和报告目前可核；较早 R3 JSON 内 `f1_status=running` 属于快照时点，不代表最终状态。
- 全量现行 Pareto 由 [metrics.csv](../performance/metrics.csv)、[协议与分组说明](../performance/pareto.md) 及 [统一绘图器](../performance/plot_cleave_pareto.py)维护。R6 子图、One-shot、Holdout、固定强度和插值工作点须各自标识，不合并为一个排序。

## 尚未补齐的审计证据

历史目录仅随 Git 提供部分子树；当前工作树未分发大量旧版本逐臂报告、原始 JSON 与 checkpoint。已有记录列出的缺项包括 `historical/v8–v35` 多版本报告、`historical/v28/qwen_turbo_cross600_summary.json`、`historical/exp1123/04_SURVEY_FOLLOWUP.md` 和 `historical/v35/data/p8_final_report.json` / `p9_paper_audit_report.json`。对这些路线，本台账引用仍在的 `historical/early-research/1111/weave/` 与 `historical/operations/1130clean/` 考古摘要作为二级证据；逐链接状态见[历史链接收束审计](../engineering/data/historical_link_closure_20261208.json)，不声称逐 checkpoint 或逐任务重新审计。Git 历史记录不能替代当前文件内容核验。历史训练微批、随机种子、计时口径和评测协议缺失时不作回填。当前工作区已核实 V18/V19、V22 clean teacher pool 与 Pool C 存在；仍缺的 V20 core KNN bank 限制上游缓存重建，最终 EMA 也不能恢复原 optimizer/RNG 轨迹。文件存在和训练入口 `--check` 通过不等于已从头重训复现。资产现状见[当前资产清单](../reproduction/ASSET_MANIFEST.md)，清理历史见[清理报告](../../cleanup.md)。
