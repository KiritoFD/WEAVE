# Performance｜统一评测与前沿

当前 CLEAVE Final 的模型与因果结论见 [System](../system/README.md)。本目录维护统一性能证据和绘图，不再承担 E/P、Conditioning 或 Decoder 的原理说明。

当前主图、机器可读总表与绘图脚本从本页链接。旧 V6–V21 累计材料见[历史总账](MASTER_LEDGER.md)，不应作为唯一或最新的评测来源；跨任务集、checkpoint lineage 和评分协议的结果继续分组报告。

当前跨组件结果见[整体实验报告](../system/OVERALL_REPORT.md)；同一输出的两种聚合见[Cross600 / All750对照](protocol_comparison/README.md)。

## 当前正式结果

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

`MASTER_LEDGER.md` 保留 V6–V21 的历史累计证据。其原始曲线、未完分支和跨期复核仍可回查；当前 Production/候选身份及最新结果请以本页和专题报告为准。

- [MASTER_LEDGER](MASTER_LEDGER.md)、[metrics.csv](metrics.csv)、[metrics.json](metrics.json)：历史跨代台账，不保证涵盖所有 V35 点；最终结果以 P8/P9/P7 原始 JSON 为准。
- [build_metrics.py](build_metrics.py)：历史聚合入口；[plot_cleave_pareto.py](plot_cleave_pareto.py)：最新图表，读取归档的原始 JSON。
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

