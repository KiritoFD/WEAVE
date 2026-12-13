# Performance｜统一评测与前沿

当前胜出系统为 V35 派生 HELIOS：E-Core `E00_pixel4_frozen` 与 P-Core `P11_dc65_k8`。本目录维护统一性能证据和绘图，不再承担 E/P、Conditioning 或 Decoder 的原理说明。

当前主图、机器可读总表与绘图脚本从本页链接。旧 V6–V21 累计材料见[历史总账](MASTER_LEDGER.md)，不应作为唯一或最新的评测来源；跨任务集、checkpoint lineage 和评分协议的结果继续分组报告。

当前跨组件结果见[整体实验报告](../system/OVERALL_REPORT.md)；同一输出的两种聚合见[Cross600 / All750对照](protocol_comparison/README.md)。

## HELIOS 最终实测

当前采用权重身份、最终任务协议和完整 90 点 JSON 汇总见 [paper_frontier_final.json](data/paper_frontier_final.json)。[metrics.csv](metrics.csv) 增补的 12 行将 P11 Cross600 实测和 E00 独立实测接入旧跨代表。CSV 保持 Cross600 主指标列语义，All750 BSS 只在先分别聚合 Cross600 与 Same150 后计算，并保留在最终 JSON 与论文记录中。

| 路径 / checkpoint | 工作点 | All750 DINO-C | DINO-S | CSD Top-1 | LPIPS | BSS | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| E-only E00 EMA β=.994, step 2800 | λ=1.00 | 0.6052 | 0.5360 | 75.20% | 0.5549 | 0.5820 | All750 实测，来源 `all_ckpts_metrics_20261211.csv` |
| E00 + P11 EMA β=.996, step 3500, K1, 2B | s=.90 | 0.5739 | 0.5896 | 84.00% | 0.5542 | 0.6734 | All750 实测，固定 I09 |
| E00 + P11 EMA β=.996, step 3500, K1, 2B | s=1.00 | 0.5260 | 0.6052 | 82.00% | 0.5778 | 0.6546 | All750 实测，固定 I09 |
| E00 + P11 EMA β=.996, step 3500, K1, 2B | s=1.25 | 0.4045 | 0.6245 | 92.40% | 0.6544 | 0.5897 | All750 实测，固定 I09 |

权重身份：E00 `08ee4406…`；P11 `5a175f4e…`。I09 为 `λ=.90, τ₀=.67, w_mul=1.20, late_boost=0`。主指标 All750 BSS 分别使用 `C=0.8×Cross600+0.2×Same150`、同样权重的 DINO-S 和 CSD Top-1 聚合后计算；All750 行不能从 Cross600-only CSV 推导。

P11 的 `s=.90` 分组读数为 Cross600 `C=.5291, S=.5744, Top-1=80.67%`，Same150 `C=.7529, S=.6508, Top-1=97.33%`。`s=1.25` 提高 Top-1 到 92.40%，同时 All750 DINO-C 降到 .4045、LPIPS 增到 .6544，因此不是均衡默认点。最终 JSON 中的 All750 汇总由相同两组测量加权计算。

`I09_combo1` 的超参筛选是 200-task 探索结果（BSS .6476）；上表数值是固定该配方后单独完成的 All750 测量。[P3](P3_10H_FINAL_REPORT_20261212.md)、[P4](P4_8H_FINAL_REPORT_20261212.md) 和 [I09 search](P4_P11_INFER_SEARCH_20261212.md) 保留较早 P11 与 P15 的原始范围。P15 或早期 P11 配方分数不取代最终 E00+P11 结果。

12 月 13 日的 [VLM 小样本评审](VLM_PERCEPTUAL_EVAL_20261213.md) 使用 Cross120+Same30，不等于冻结 Test750；首组使用旧本地 `deploy_bundle_v35`，后续 P11 s=.85 比较是独立轮次。该评审只作感知补充，不混入 All750 排名。

## 历史正式结果与机制专题

以下结果用于历史证据和组件验收，不改变当前冠军身份。

| 入口 | 内容 |
|---|---|
| [Pareto 三联图](figures/cleave_pareto_triptych.svg) | E-only 与 E→P 的完整前沿、目标分类率与速度 |
| [交互图](figures/cleave_pareto_latest.html) | 历史及定稿工作点 |
| [P8 原始 JSON](../archive/README.md) | 最终44M系统的质量、效率与参数 |
| [P9 原始 JSON](../archive/README.md) | 高内容补点、同 latent Decoder、单核/双核、Holdout |
| [P7 原始 JSON](../archive/README.md) | 原生 E 四档、P-only、E→P |
| [3060 优化结果](../system/optimization/RESULTS.md) / [兼容蒸馏验收](../system/optimization/DISTILLATION_RESULTS.md) | 双路径测速、实际 NFE 与完整质量门控；新F7组合另待验收 |
| [3060 独立部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md) | 最终 `compile_ps` 两路750非劣门、同快照B1/B4常驻速度与可复现包 |
| [3060 最终快照分段 Profile](data/3060_deploy_components.json) | 最终 `compile_ps` 配置同SHA、E/P两路B1/B4事件计时与各层占比；文档说明计时开销边界 |
| [3060 四/六步与原型精简](../system/optimization/3060_SIMPLIFICATION_RESULTS.md) | 五臂各750项；四步在容差内通过，移除Core精选未通过；附配对CI和同轮B1/B4测速 |
| [R6 纯 latent 2×2 与积分步数](../system/optimization/3060_R6_LATENT_RESULTS.md) | 四臂各2800更新、56份Test750评测；Haar/Huber配对效应和独立六档四/六步门控，附矢量图 |
| [E-Core SWD损失训练消融](../system/optimization/3060_SIMPLIFICATION_RESULTS.md#e-core-swd训练对照) | 同初始化两臂独立训练；保留moments/结构/GAN/全判别器，仅关闭两项SWD损失权重；运行状态与最终质量统计随报告更新 |
| [Dense E/P 曲线](dense_knob/REPORT.md) | 167个完整750任务档位；速度沿用历史记录，本次没有重测 |
| [P-Core SWD 消融](swd_ablation/README.md) | 单种子、相同推理设置的五档配对统计；训练侧结论不当作推理提速 |
| [R4.1 配方结果](protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md) | 2026-11-30完整报告与仍缺项；与11月29日运行快照区分 |
| [R6.1 实验结果汇报](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) / [完整矩阵与部分曲线 Pareto](figures/r6_1_canonical.html) | 18 臂、144 个 full750 端点评测；108 个正确目标点、36 个错目标控制；额外曲线 25/35 checkpoint、50/76 新点、0/9 复用，13:14 核验已中断，不作为完整曲线 |
| [R6.1 早停 CPU 证据与验证计划](../archive/historical/experiments/r6_1/CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md) / [机读诊断](data/r6_1_early_stop_analysis_20261203.json) | Python 标准库分析 50 个 checkpoint 强度点评测及旧 gate JSONL；2800 是已测子集的事后双强度 minimax-regret 点，不是在线停止规则 |
| [E/P 内部早停信号探索](EARLY_STOP_INTERNAL_SIGNALS_20261212.md) | CSV 回顾性质量曲线、4090 上68个单臂权重CPU探针、四条密集轨迹日志/参数动力学、成熟前缀与已完成他臂历史留一回放；有探索性信号但无可部署自动停止器 |
| [Checkpoint 动力学与功能探针](INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md) | P05 后期逐模块参数轨迹、7个未评分权重候选、训练合同正确的P00/P05多检查点CPU条件响应面板；不把训练域响应当质量分数 |
| [R6.1 E 续跑 Pareto 图](figures/r6_1_training/continuation_20261203/r6_1_e_continuation_20261203.html) | 固定 test750、Cross600；E111/E110 基线 + 十个原生 E 臂，共 12 臂、72 个正确目标点；24 个错目标控制不入图；前沿只用实测正确目标点 |

## 历史台账与绘图

`MASTER_LEDGER.md` 是冻结的 V6–V21 历史叙述与分数，不是当前研究总账。新实验结论以 [docs/exp/EXPERIMENT_LEDGER.md](../exp/EXPERIMENT_LEDGER.md) 为权威；当前模型和曲线以本页及 `data/paper_frontier_final.json` 为准。

- [MASTER_LEDGER](MASTER_LEDGER.md)、[metrics.csv](metrics.csv)：冻结历史 Cross600 表，另含 12 行有来源的 E00/P11 最终 Cross600 读数。
- [metrics.json](metrics.json)：较早版本的历史派生表，未含最新 12 行；避免用旧脚本覆盖 `metrics.csv`。运行 `python docs/performance/build_metrics.py --append-final-measurements` 可幂等地补入 E00/P11 当前结果，并保留已有 531 行历史记录。
- [build_metrics.py](build_metrics.py)：历史聚合入口及显式的最终行增补选项；[plot_cleave_pareto.py](plot_cleave_pareto.py)：旧图表脚本，不含 All750 BSS 的新结果。
- [pareto.md](pareto.md)：非支配计算、外部基线与图例规范；历史协议不得冒充当前质量。
- 代表性输出图在执行端的 images / runs 等未跟踪目录；不能因 README 提及就假定 Git 内存在。

从仓库根运行：

~~~bash
python docs/performance/plot_cleave_pareto.py
python docs/performance/plot_r6_1_continuation.py
~~~

仅刷新 canonical 中的 R6.1 研究分面，不重绘历史与部署图：

~~~bash
python docs/performance/plot_cleave_pareto.py --r6-1-canonical
~~~

历史台账重建（需相应历史资产）：

~~~bash
python docs/performance/build_metrics.py
~~~

## 统一比较约束

正式评测完整 test750（Cross600 主读数 + Same150 无旁路），S10 解码（显式 decoder-only 对照除外），冻结裁判。DINO-S Max 是目标画派库相似度，不能代替指定参考图忠实度。诊断臂与纯噪独立配置单列。等 C 比较只在真实工作点夹逼范围内插值。计时分清 E-only、E→P、实际模型调用、单条件等价 NFE、硬件、batch、后端及缓存范围。B16 的 ms/img 是吞吐折算，不是 B1 交互延迟。历史 V8 原版 decoder 口径不能直接混入 S10 对比。新的3060数据写入 performance/data，固定原始记录后再更新组件结论和图。

