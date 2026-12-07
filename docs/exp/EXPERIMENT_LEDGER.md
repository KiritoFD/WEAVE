# CLEAVE / WEAVE 实验台账

> **R6.3状态更正（2026-12-08）**：计划文件含2026-12-04 22:19历史执行增补；该记录所链接的结果报告与raw尚未在当前checkout独立核验，以下“计划”表示未完成本次独立验收，不表示完全没有历史运行记录。当前消融状态见[消融进度](../ablation/progress.md)。

本台账按照研究问题而非迭代编号组织，并将版本号保留为实验标识。每个阶段只摘要最能改变方法判断的实验。指标不能跨协议直接排序。早期报告的 all-750、600/150、Quick200、V9 双域 60 任务，以及后期 Test750 的 Cross600 / Same150 是不同口径。

机器索引 [experiment_index.json](data/experiment_index.json) 为同一组条目的筛选入口。历史证据优先看相应原报告或逐任务结果，当前系统身份与生产配方以 [整体报告](../system/OVERALL_REPORT.md) 和 [训练配方交接](../performance-final/README.md) 为准。版本综述中的结论不覆盖训练 manifest、实际 checkpoint 和评测原始行。

## 证据和状态约定

`adopted` 表示当前生产或正式研究协议已采用，`candidate` 表示证据支持继续考察但未完成全套验收，`rejected` 表示指定假设、训练配方或具体实现未过其门槛，`incomplete` 表示未执行、被中断或缺少必要的完整证据。拒绝只针对所测路线和条件，不外推为一般定理。

质量结果应注明任务集、指标、强度、解码器及权重类型。参数量、纯训练时间、阶段墙钟、峰值显存和推理 NFE 分开记录。置信区间若按源图配对 bootstrap 计算，只表示固定 checkpoint 下的任务抽样不确定性，不代替训练种子方差。

## 2026-12-08部件消融增补

新冻结A矩阵177/177、132750条评分及A4等内容/A5交互统计已验收；旧batch96seed42真实训练B1四格40点和B2三变体30点已回收，合计52500条同序Test750评分，online/fixed994与相同生成器初始化单独核。它们是一个训练seed的任务源簇区间，不能替代三seed方差。新batch32 E21、batch64 P12和新batch32seed42的70点评测正在双卡串行运行，不用旧权重补新矩阵；C和多seed质量仍未完成。[完整指标](../ablation/metrics.md) · [结论与配对区间](../ablation/conclusions.md) · [当前进度](../ablation/progress.md)。下文20项机器索引是代表性历史研究，不冒充当前全量矩阵。

## 按科学问题整理的实验脉络

| 科学问题 | 代表实验与发现 | 当前判定 | 主要证据 |
|---|---|---|---|
| 保留高频源信息能否增加风格迁移？ | 早期空间高频支路 DINO-S 达 0.4901，但 DINO-C 仅 0.4043、LPIPS 0.5382。按子带聚合的支路在同一历史设置下取得 DINO-S 0.4886、DINO-C 0.7981、LPIPS 0.2966。增大残差不能稳定改善整体前沿。 | 子带及结构约束比无约束空间注入稳健。历史裁判与任务口径不可与现行 Test750 混排。 | [早期实验考古](../1111/weave/01_early_model_and_v4_v5.md) |
| 拼贴伪 GT 是不是可靠监督终点？ | V4 发现迁移量约 93.34% 落在 LL，P5 名义 25% 的 patch 覆盖实际约 23.40%，样本可达风格收益仅保留约 53.8%。S1 的 Cross600 DINO-S 0.3747、DINO-C 0.8621、LPIPS 0.2515，未过预设门。 | 必须同时检查伪标签语义、空间覆盖和模型可达性。 | [V4/V5 考古](../1111/weave/01_early_model_and_v4_v5.md) |
| 更强生成先验或更大网络能否解决端点问题？ | V5 latent Oracle 多臂的目标 ΔT 大多在 ±0.01，Route C 双种子 Cross600 ΔT +0.0289，但 DINO-C .8093、DINO-S .4162，未过完整成功门。 | V5 只否定该监督终点与预算，不构成 latent 不可迁移定理；后续监督目标需重新定义。 | [V4/V5 考古](../1111/weave/01_early_model_and_v4_v5.md) |
| 直接映射、ScoreDiff 和判别方向能否给轻量模型强风格梯度？ | V6 Score Difference 12 步强迁移在原报告口径下 Top-1 .2370、DINO-S .8469，但 DINO-C .9125、与同风格/去风格基线不可混比。R1 Oracle 将 Q2a 直接模型 Cross600 Top-1 从 6.0% 提至 34.3%，同时内容与 LPIPS 代价明显。R2 蒸馏没有达到 R1 教师水平。 | Oracle 能帮助定位可用编辑方向；蒸馏不自动保留教师收益。R2 某些早期 CI 的 cluster 重采样实现有缺陷，微小差异不应宣称显著。 | [V6/R1/R2 考古](../1111/weave/02_v6_direct_scorediff_ablation.md)、[R1/R2 报告摘要](../1111/weave/04_r1_oracle_distill_r2.md) |
| KDE、检索目标、DWT 或 DINO 密度监督是否改善特异迁移？ | V7–V11 多条路线在各自 50/200/600/Quick200 设置中出现生成崩塌、保守无操作、恢复对齐而非目标特异性，以及目标分布指标与下游识别不一致。V10 混合采样将 Quick200 Top-1 约 .11 提至 .13，但未解决 Rococo 等困难类。部分 SWD 梯度曾为零，不能按原错误实现作无效结论。 | 多数路线未采用；保留机制负结果，修正实现问题后的局部对照单独解读。 | [V7–V11 汇总](../1111/weave/03_v7_to_v11_distribution_routes.md)、[总性能账本](../performance/MASTER_LEDGER.md) |
| 自配对 Flow Matching 学到生成能力，是否等于跨风格编辑？ | V15–V18 的自配对与去风格控制表明二者并不等价。扩容到 34.2M 的一臂在 τ₀=0 自配对生成 Top-1 达 49.3%，但 τ₀=0.7 编辑为 6.67%；V18 自配对控制约 18.67%。V17 P2_S4 在其 750 评测为 13.33%。 | 源风格后验锁定和监督目标是关键问题；这些结果限于对应配方与强度。 | [历史结论总账](../performance/MASTER_LEDGER.md)、[阶段考古](../1130clean/01_WEAVE_experiment_archaeology.md) |
| 内容条件是否泄漏源风格二阶统计？ | V19–V21 的对角白化仍保留通道协方差，留出 Gram probe 可达 92.33%。Stiefel 极分解 Q32 将 Gram 分类压至约 20% 随机水平，报告数值误差约 2.21×10⁻⁴。空间布局 probe 仍约 76.33%。 | 支持“消除所测二阶 Gram 风格信息”，不支持“完全去除所有风格信息”。 | [总性能账本](../performance/MASTER_LEDGER.md)、[架构报告中的 Q32 核查](../performance-final/01_E_CORE.md) |
| 不对称 E/P 双核如何分担任务？ | R4.1 78 项队列含复用/缺口，结论为局部工作点改善但没有全谱支配 V35。其双核强风格 s=1.5 Top-1 91%，续训 E+P 候选87%，内容/LPIPS有改善而识别下降。V35 固定 P 起点干预中 s=.85 raw-source/正确条件 Top-1 2.50%、E+A3 草稿55.00%。E 11.13M、P 44.54M。 | 生产采用 V35 的 E-only 与 E→A3→P 分工。实测支持当前任务和路径的职责设计，不能推广为所有单核架构都不可行。 | [R4.1结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3证据账本](../CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md) |
| E 草稿和 A3 解析重构是否改变 P 起点？ | A3 不引入参数，以亮度与色度统计重构草稿。R3账本报告其在对应V34实验、匹配内容C=.50/.61/.70下 DINO-S 分别约+.0104/.0107/.0090。V35评测中 E+A3 输入同一冻结P后，s=.85 Top-1 55.00% 相对仅E草稿 51.67%。 | A3 已是生产接口；定点结果支持当前配置，V34等内容结果和V35固定强度结果分开报告。 | [V35实际端点](../../runs/v35_final/p9_paper_audit_report.json)、[R3机制审查](../CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)、[系统复现接口](../performance-final/03_SYSTEM_AND_REPRODUCTION.md) |
| Pool C、模型容量和训练长度如何改变编辑前沿？ | V28/V29将自配对流扩展为teacher pool与Pool C端点组合；V29多臂3500步的目标Top-1高于各自5000步观测值，例如P2b s100 71.17%→66.83%、P3 72.67%→67.17%、P4 75.50%→70.83%。V34同配方扩容22.29M→44.54M使 s150 Top-1 从约76%升至91.17%。R6.1另有独立2000/2500/2800/3500/4000/5000步和密集单轨迹测量，曲线非单调。 | 单组时长和扩容结论限于特定模型/训练轨迹；尚未证明 Pool C比例的训练seed级独立因果。密集 P111 轨迹只支持候选区间，不能当在线早停。 | [V28–V35考古](../1130clean/01_WEAVE_experiment_archaeology.md)、[R6.1完整结果](../CLEAVE_R6.1_RESULTS_20261203.md)、[V35训练证据](../performance-final/04_EVIDENCE_AND_TUNING.md) |
| R4/R5 的学习率、β₁、loss 和 EMA 扫描是否产生新生产配方？ | R4.1的完整分析在339份full750逐任务评测中报告多个指标权衡，队列 `COMPLETE_WITH_GAPS`，没有变体全谱超越原版。R5中E01在λ=1 Top-1 +4.17pp [1.50,6.83]且LPIPS−.0033，低档无同向收益；E02在λ=.75 Top-1 +4.83pp但DINO-C−.0131、LPIPS+.0160。P04 0.5× LR在s=1.5 Top-1 +12pp伴随DINO-C−.0222、LPIPS+.0075。 | R5 E01/P04保留为各自强度取向的候选，未进入生产。不同EMA权重并非训练seed复现；R6.1有自己的独立合同，不覆盖旧单seed结果。 | [R4.1](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)、[R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R5训练成本](../system/optimization/training/R5_TRAINING_COST.md) |
| 剪枝 Decoder 是压缩还是质量机制？ | S10 结构剪枝与真实 RGB L1/LPIPS 恢复将 decoder 从49.49M减至10.66M。V35固定 latent/schedule下，P s=.85时S10B相对SD-VAE的目标Top-1 +7.33pp，DINO-C −.01477、DINO-S +.00786、LPIPS −.00252，源图聚类 CI 均见汇总；s=1.00的目标Top-1差+12.17pp。 | S10为统一研究解码协议，具有明确指标取舍，不能称所有维度占优。 | [Decoder训练与复现合同](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)、[V35逐臂评测](../../runs/v35_final/p9_paper_audit_report.json)、[R3固定latent审计](../CLEAVE_PAPER_REVIEW_R3/05_3060_S3_4H.md)。原 historical/v6 评分路径不在当前 checkout，因此训练早期细节按当前交接文档和R3复核为准。 |
| E-Core 是否可删像素监督或分布约束？ | R6 3060 纯 latent 四臂不计算 RGB moments、GSS、GAN，λ=.75 的 E-only Cross600 Top-1 约 26.25–28.83%，错目标 2.50–3.67%；固定 P 接 E 草稿为 42.75–45.83%。这证明 latent 目标有条件响应，但不能识别 RGB 监督各自贡献。R6.1 E 消融显示 GAN-only 的 Q 高于完整臂但 Top-1 低，Moments+GAN 在识别率上有利。 | 尚无 E-Core RGB loss 全面可删的证据。R6.1 E 臂单 seed、固定 Test750。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md)、[R6.1 结果](../CLEAVE_R6.1_RESULTS_20261203.md) |
| P-Core 训练能否去掉昂贵的 S10 SWD？ | 单个 R6.0 No-SWD 3500 步臂在匹配 P8 Final Schedule 上，与现存 P8 SWD-on checkpoint 配对。五档 Top-1 变化约 +0.17、+0.67、+1.83、+0.17、−1.50pp；内容/LPIPS 多数有利，风格 DINO 差异较小。比较跨种子和 trainer revision。 | P SWD-off 是强候选，非独立种子等效或正式替换。SWD 不在推理路径，不影响推理速度。 | [SWD 消融报告](../performance/swd_ablation/README.md)、[配对分析](../performance/swd_ablation/analysis.json) |
| 训练时长、batch、优化器与 EMA 如何影响质量？ | R6.1 完成18臂、56,700 updates、144个Test750端点评测。P2500 比 P111 的 s=1 Top-1 +6pp、Q −.045；P5000 在 s=1 的 Q、Top-1、LPIPS 均差于 P111。E 更长训练提高 Top-1 但不一致提高 Q。B256 micro 比 B128 micro 吞吐约 +0.31%，显存增加约10.06 GiB。 | 训练峰值随质量指标和强度改变，不支持“越久越好”或一个指标决定全谱选点。EMA/online 不是独立种子。 | [R6.1 结果](../CLEAVE_R6.1_RESULTS_20261203.md)、[矩阵快照](data/experiment_index.json) |
| EMA、Online 与内部早停信号能否替代固定周期选择？ | R4/R5的EMA β与ramp评价主要在固定训练轨迹内比较权重；它们不是独立训练重复。R6.1 P111密集fixed_996曲线在已测点 s=.85 Q峰为2800步、s=1 Q峰3200步、Top-1峰约1900步。CPU probe仅一条轨迹，且草稿、τ₀、引导和主评测不匹配，2800步 SHA 未验证。 | R6 自动stop尚无跨seed、前瞻因果预测和净成本验证。R6.3文档为计划且明确只做shadow，不是已完成实验。 | [R5分析](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md)、[R6.1结果](../CLEAVE_R6.1_RESULTS_20261203.md)、[R6.1早停分析](../performance/data/r6_1_early_stop_analysis_20261203.json)、[R6.3计划](../CLEAVE_R6.3_4090_ONLINE_EMA_EARLY_STOP_PLAN.md) |
| P-Core 能否仅用 latent Flow Matching 训练？ | R6 在3060上做四臂、共享初始化/数据/随机流的 2,800 update Huber×Haar 因子对照。Haar .20→.40 在 λ=.75 令 Cross Top-1 +2pp，同时 DINO-C −.02279、LPIPS +.02616。 | 纯 latent 路径对目标条件有响应，但强度增益伴随内容成本。R6 主结果是 E-only 与固定 P 诊断，并未证明它可替代生产 P。 | [R6 latent 消融](../system/optimization/3060_R6_LATENT_RESULTS.md) |
| 积分步数、CFG 与实时推理如何折中？ | 固定 V35 权重的 R6 3060 配对 Test750 对照中，四步在6档中5档通过预设非劣门，1.25档未过 Same150 门；五步补测后通过。四步每图20次 P 条件评估，六步28次，均不含1次 E。 | 发布配置仍为六步。步数结论限于这一 checkpoint、硬件和已测强度。 | [R6 latent 推理结果](../system/optimization/3060_R6_LATENT_RESULTS.md)、[推理性能数据](../performance/r6_latent/paired_inference_results.json) |
| 推理部署优化是否通过质量门？ | 3060 同轮纯 PyTorch 优化的 E→P B1/B2/B4 加速约1.68×/1.90×/1.77×，16臂×750质量门通过；A0 TRT FP16六档通过。Fast-5 严格复核仅部分档通过，全谱 CFG 学生有档位损失。 | 采用质量门通过的优化项；速度必须附硬件、batch、I/O 与稳态边界。未验收的 Full TRT 不列为现行生产。 | [整体报告部署审计](../system/OVERALL_REPORT.md)、[profile 汇总](../performance/data/3060_profile_summary.json)、[蒸馏汇总](../performance/data/3060_distillation_summary.json) |
| 开放域参考迁移、外部泛化与新域适配如何？ | V36/V37 One-shot及Artist/Movement-OOD评测显示实例跟随并有等内容代价。R3完成fresh Artist-Holdout-750：750跨风格任务、150源、38画家、15臂及required stages全部完成。此新合同为独立重建，不是历史spec逐字节复现。fresh F1中 P 相对StyleGallery同内容目标Top-1 +10.24pp [6.81,13.44]，DINO-S +.00231 CI跨零，LPIPS −.01783 [−.02770,−.00807]；One-shot同参考内容处Inst-DINO-S −.08863、Inst-CSD −.09662，两CI均负。 | V36 P+A3仍是正式One-shot。闭集分类收益不能解释为实例笔触优势，也不能据此宣称山水泛化；当前山水代码修改尚无评测。 | [R3 F1完成报告](../CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json)、[S1审查](../CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md)、[V37结果](../one-shot/V37_RESULTS.md)、[整体报告](../system/OVERALL_REPORT.md) |

## 指标与工作点核对

- 固定 44M P 在 s=1.00 换完整起点得到 +58.50 pp，等 DINO-C=.61 得 +35.62 pp [32.20, 38.76]。部署消融 25/25 臂已核对同序 Test750，覆盖起点、原型、瓶颈条件和引导。 [消融汇总](CLEAVE_ABLATION_AUDIT_AND_PLAN.md)
- 当前闭集生产质量表按 Test750 的 Cross600 主读数、Same150 恒等控制分列，S10/S10B 为统一解码器。V35 s=1.00 的 Cross600 DINO-C/S/目标 Top-1 为 .5502/.5597/69.67%；s=1.50 为 .3435/.5919/91.17%。强度改变对应不同工作点，不能将分类率的提高写成所有质量维度同时提升。
- `docs/performance/MASTER_LEDGER.md` 是 V6–V21 历史汇总，正文存在旧快照、协议混合和后来被修订的叙述。本文仅把其可与原报告对应的数字当历史线索，不把它当现行主榜。
- 2026-11-29 的 R3 证据账本先冻结 test750 开发集机制复核，随后 2026-11-30 的 `REVIEW_S1.md` 与 `evidence/f1_final_report.json` 完成了 fresh Artist-Holdout-750 的 15 臂统一评分及 30 组 source/artist 配对。旧历史 F1 spec 字节无法复原，但 fresh F1 样本身份、hash、逐任务合同和报告目前可核；较早 R3 JSON 内 `f1_status=running` 属于快照时点，不代表最终状态。
- 全量现行 Pareto 由 [metrics.csv](../performance/metrics.csv)、[协议与分组说明](../performance/pareto.md) 及 [统一绘图器](../performance/plot_cleave_pareto.py)维护。R6 子图、One-shot、Holdout、固定强度和插值工作点须各自标识，不合并为一个排序。

## 尚未补齐的审计证据

旧 V4–V37 的原始报告曾指向的 `docs/archive/historical/` 子树在当前 checkout 中不存在。对这些路线，本台账引用仍存在的 `docs/1111/weave/` 与 `docs/1130clean/` 研究考古摘要作为二级证据，没有声称逐 checkpoint 或逐任务重新审计。Git 对历史报告的 log 引用也不能替代当前文件内容核验。历史训练微批、随机种子、计时口径和评测协议缺失时不作回填。当前工作区已核实 V18/V19、V22 clean teacher pool 与 Pool C 存在；仍缺的 V20 core KNN bank 限制上游缓存重建，最终 EMA 也不能恢复原 optimizer/RNG 轨迹。文件存在和训练入口 `--check` 通过不等于已从头重训复现。资产现状见[当前资产清单](../reproduction/ASSET_MANIFEST.md)，清理历史见[清理报告](../../cleanup.md)。
