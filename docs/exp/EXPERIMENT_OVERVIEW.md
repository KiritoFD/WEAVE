# WEAVE 实验总括与索引

**更新时间：2026-12-09。** 本页是高层实验总括与索引：先交代哪些证据改变了方法选择、当前采用什么、哪些研究线仍待验收，再链接到逐项实验和原始记录。详细研究问题脉络见[实验台账](EXPERIMENT_LEDGER.md)，全指标矩阵见[消融指标](../ablation/metrics.md)，逐项运行以 run manifest、逐任务评分和原始日志为准。

## 一页读懂实验主线

| 阶段 | 问题与结论 | 保留状态 | 权威索引 |
|---|---|---|---|
| V4–V18：监督目标与源风格锁定 | 拼贴伪标签可达性有限；直接分布/检索目标有崩塌、无操作或通用恢复偏置；单纯扩大自配对模型提高重建不等于跨风格编辑 | 具体路线判负，负结果保留；历史协议之间不直接排名 | [科学问题台账](EXPERIMENT_LEDGER.md) · [负结果与边界](negative-results/NEGATIVE_RESULTS.md) |
| V19–V26：PRISM、条件空间与开放参考 | 正交商—纤维、A3 与 Stiefel/Q32 为后续系统提供机制证据；闭集 prototype、任意单参考和内容保持是不同任务，不能把单轴 DINO-S/Top-1 提升写成全指标支配 | 作为历史研究链归档；未覆盖当前闭集生产基线 | [历史 V6–V21 汇总](../performance/MASTER_LEDGER.md) · [系统组件证据](../system/final/README.md) |
| V27–V35：闭集双核定型 | E 负责高内容编辑，强重绘走 E→A3→44.54M P C2→S10B；统一 Test750 的质量—强度工作点可复核 | **V35 Final 为当前生产基线** | [整体报告](../system/OVERALL_REPORT.md) · [系统定型](../system/final/README.md) · [V35 配方](../training/V35_PRODUCTION.md) |
| R4/R5/R6：训练和推理候选 | 多项局部工作点改变 Top-1、内容或 LPIPS 的折衷；单 seed/跨 trainer 对照不等于独立种子因果。R6.3 early-stop 仍是计划 | 保留候选和负结果，不替代 V35；具体阶段完整度按各报告 | [R4.1 完整结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md) · [R5中期结果](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md) · [R6.1归档](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) |
| V36/V37 与 Artist-Holdout | V36 P+A3 仍是开放域 One-shot 基线；V37 指定 Reference E 续训未达到替换门槛。fresh Artist-Holdout 是独立新合同，结果不能回填为旧合同重现 | V36 保留；V37指定路线判负；fresh holdout 已完成但不证明实例笔触全面胜出 | [One-shot 总览](../one-shot/README.md) · [V37结果](../one-shot/V37_RESULTS.md) · [R3/F1证据](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json) |
| R5-WikiArt / P2A-256 新域适配 | 新域 E/P 运行从 V35 主线配方派生，采用新缓存与 P 自蒸馏 teacher；不是原 V35 checkpoint 续训 | 训练与每域9臂 Test750 评分已完成；summary 和指标已本地核对。13,500张图片及features/checkpoint完整包仍未回收；P2A类别不平衡且y16评测路径偏离正式主线，须单列协议解释 | [新域配方](../training/ADAPTATION_R5_P2A.md) · [4090结果摘要](../ablation/ADAPT4090_RESULTS_20261209.md) |

## 当前运行与待验收状态

以下状态按 **2026-12-09 最近可读机器记录**列出。4090 和 3060 的运行状态容易随连接/队列变化；必须先看各自实时 session、worker、状态文件和产物，不能拿旧的 `RUNNING` 快照当当前事实。新域训练和评分已结束；PNG与特征归档的本地回收仍未完成。

| 工作线 | 最近确认的事实 | 尚未完成或限制 | 状态依据 |
|---|---|---|---|
| A1–A5 冻结权重矩阵 | 177/177 臂、132,750 条评分已验收 | 仅推理干预，不是训练因果或多 seed 结论 | [A/B/C进度](../ablation/progress.md) · [全指标](../ablation/metrics.md) |
| B1/B2、P、C 与多 seed | 旧 batch96 seed42 B1/B2 结果已回收；更小 batch 和后续训练臂在不同 release/队列中运行过 | seed44/3060 SSH 故障后的当前状态不确定；P Test750、C线和三 seed 汇总不能据旧状态断言完成 | [进度快照](../ablation/progress.md) · [计划](../ablation/plan.md) · [结论](../ablation/conclusions.md) |
| 4090 新域 Test750 | R5 scoring 状态 `all_evaluation_complete`，P2A recovery 状态也记录 complete；4090 `adapt4090_main`/delivery 操作 session仍需看实时队列 | PNG/features/checkpoint完整包仍需独立传输并SHA验收；当前本地仅有summary、指标与小型manifest，不据此宣称图像包已回收 | [新域结果](../ablation/ADAPT4090_RESULTS_20261209.md) · [现场记录](../ablation/ADAPT4090_CURRENT.md) |
| 新域外部基线 | 当前无可复核的完整 StyleGallery / Qwen-Image 同合同结果 | 固定模型版本、reference/test隔离、750任务和S10口径后再比较 | [新域资产/协议](../training/ASSETS_AND_REBUILD.md) |
| 4090 冗余 checkpoint 清理 | R5 同步重复 `resume.pt` 14份、R4已终结训练的step-200/400中间 resume 20份已删除；各自更晚的完整 final resume 与所有实验结果/记录保留 | 其它权重仍需按评分和研究价值分组选优，不按扩展名批删 | [保留与清理清单](../training/CLEANUP_AND_RETENTION_20261209.md) · 本地机器总账见 `backups/training_v35_20261209/4090_audit/` |

## 采用的质量解释边界

- 当前统一闭集口径为 `Test750 = Cross600 + Same150`。All750 是同一组输出的聚合；不把 Same150 当跨风格泛化成绩。
- 强度 Top-1 变高通常伴随内容结构/感知变化。V35 的各档是质量—强度工作点，不把某一个分类率说成全面质量胜出。
- 生成端 Zero-DINO 不代表上游缓存/教师的整个数据血缘从未用 DINO；教师、特征 cache、生成网络和裁判分别描述。
- 配对 bootstrap CI 只刻画固定权重下源图/任务抽样，不替代训练 seed 方差。跨 seed、跨 trainer、跨数据、跨解码口径要分开列。
- 负结果按具体实现、预算和协议绑定。V10 零梯度等实现缺陷与修正后的实验分开；未执行、被跳过或缺原始证据的路线标 `incomplete/unknown`，不写成判负。

## 机器索引与深读路径

1. 先读本页判断主结论和当前未验收项。
2. 按科学问题读[完整实验台账](EXPERIMENT_LEDGER.md)；其中 [`data/experiment_index.json`](data/experiment_index.json) 仅是 **20项代表性研究的查询索引**，不是全仓运行清册。
3. 看[负结果台账](negative-results/NEGATIVE_RESULTS.md)理解哪些结论被否定及边界。
4. 检查当前机器状态时读[消融进度](../ablation/progress.md)，检查逐行结果时读[全指标](../ablation/metrics.md)和各run的 manifests/JSON。
5. 生产权重/训练 recipe 看[V35最佳配方](BEST_RECIPES.md)、[V35训练说明](../training/V35_PRODUCTION.md)及[资产清单](../reproduction/ASSET_MANIFEST.md)；归档材料状态看[历史档案说明](../archive/README.md)。

## 当前采用结论

闭集五画派生产系统采用 **V35 Final**：E-Core 单独承担高内容编辑；强风格重绘使用 `E→A3→P-Core C2→S10B`。E 为 11.13M 参数、2,800 更新、选定 EMA .994；P 为 44.54M 参数、3,500 更新、选定 EMA .996；S10B 为 10.66M 参数。这是固定目标标签的五风格系统，不等于任意参考或开放域迁移。

| V35 工作点 | Cross600 DINO-C | DINO-S | 目标 CSD Top-1 | 结论 |
|---|---:|---:|---:|---|
| E λ=.50 | .8141 | .4210 | 31.67% | 内容保持强，风格变化较弱 |
| E λ=.75 | .7204 | .4671 | 45.33% | 中间编辑强度 |
| E λ=1.00 | .5502 | .5597 | 69.67% | E-only 目标编辑 |
| E→A3→P s=1.50 | .3435 | .5919 | 91.17% | 目标风格识别强，内容代价明显 |

读数均为 `Test750 = Cross600 + Same150` 协议中的 Cross600 工作点；高风格 Top-1 不能单独说明内容/感知质量更好。详细全指标和Same150见[整体报告](../system/OVERALL_REPORT.md)，配方身份见[最佳配方](BEST_RECIPES.md)和[系统训练合同](../system/final/README.md)。

## 主要机制结论

| 证据 | 当前结论 | 范围限制 |
|---|---|---|
| E 草稿与 A3 起点 | 目标导向草稿显著改变固定 P 的目标响应；A3 收益取决于输入起点 | 固定 checkpoint、强度与任务的闭集干预，不等于等内容全面胜出。见[消融结论](../ablation/conclusions.md)。 |
| Stiefel Q32 | 将所测二阶 Gram 风格探针从约 92.33% 压到约 20% 随机水平 | 空间布局探针仍约 76.33%，只支持消除所测二阶泄漏。见[系统报告](../system/OVERALL_REPORT.md)。 |
| V34 容量复验 | 同配方扩容 22.29M→44.54M 后，s=1.50 Top-1 约 76%→91.17% | 只证明该数据、架构与训练轨迹的容量效应，不外推所有扩容路线。 |
| V19–V21 PRISM 几何研究 | 正交商—纤维与 Q32 形成后续双核系统的重要表征/条件基础 | 属于当时的研究结果；闭集 prototype 与任意参考不可混报，V21 风格分数提升没有建立内容—风格双轴全面支配。见历史[MASTER_LEDGER](../performance/MASTER_LEDGER.md)。 |

## 重要负结果

- V10.1 的近邻检索目标不等于风格分布梯度；V10.2 的恢复对齐不等于画派特异性。V10 旧实现里的零梯度问题与修正后的对照必须分开解释。
- V13 所测局部 DWT token 不足以作为语义画派载体；V15–V18 的自配对生成能力不等于跨风格编辑能力。
- R4/R5/R6 的候选多在特定工作点改变内容、风格或 LPIPS 的权衡，未替换 V35 Final。R6.1 是单训练 seed 的研究矩阵；R6.3 早停还是计划，不能称为已验证策略。
- V37 的指定 One-shot Reference E 续训路线未通过替换 V36 P+A3 的门槛；fresh Artist-Holdout 是不同的评测合同。

这些否定绑定于被测实现、训练数据、预算和协议，不外推为方法家族定理。每项证据及 `rejected / candidate / incomplete` 的边界见[负结果台账](negative-results/NEGATIVE_RESULTS.md)。

## 当前研究与运行状态

| 工作线 | 最近可引用状态 | 尚未完成 |
|---|---|---|
| A1–A5 固定权重矩阵 | 177/177 臂、132,750 条评分已验收 | 这些是推理部件干预，不构成训练因果或多 seed 结论 |
| 旧 batch96 seed42 B1/B2、小 batch E seed42 B1/B2 | 对应结果按各自协议验收 | 新 batch32/64 P、C 和三 seed 汇总仍缺 |
| P V4、B3/B4、C 与多 seed | 以进度页顶部时间戳为准 | P Test750 评分、C 线和多 seed 质量未齐；3060 SSH 故障后的队列状态为 UNKNOWN，不能按旧 `RUNNING` 记录重启或宣称完成 |
| R5-WikiArt / P2A-256 | 4090 run status 记录 P/E 均 `TRAINED`；2026-12-09 汇总了每域9臂 Test750 指标 | PNG/features/checkpoint完整包仍待传输和SHA验收；P2A y16评测分支不同于正式主线，跨协议比较必须单列 |
| 新域外部基线 | StyleGallery 与 Qwen-Image 尚无可复核的完整对照 | 运行权重、参考集和任务表合同必须匹配后再启动 |

**时间边界：** A/B/C 最新可引用快照在[消融进度](../ablation/progress.md)顶部，时间为 2026-12-08 23:15；这是快照，不是2026-12-09的实时状态。R5/P2A 的 2026-12-09 汇总见[新域结果](../ablation/ADAPT4090_RESULTS_20261209.md)，PNG/逐图原始包是否完整可回收须单独核对。

## 权威证据导航

- [完整实验台账](EXPERIMENT_LEDGER.md)：按科学问题组织的跨版本证据。
- [负结果与边界](negative-results/NEGATIVE_RESULTS.md)：具体被否定的假设和未完成路线。
- [消融计划](../ablation/plan.md)、[进度](../ablation/progress.md)、[结论](../ablation/conclusions.md)、[全指标](../ablation/metrics.md)：当前矩阵定义与评测数据。
- [V35最佳配方](BEST_RECIPES.md)、[训练恢复与资产说明](../training/README.md)。
- [性能台账](../performance/MASTER_LEDGER.md)：主要覆盖 V6–V21 的历史材料；不是当前 V35 榜单。
- [历史档案说明](../archive/README.md)：缺失原始报告、报告级二手证据及可追溯边界。
- [4090 runs 总账](WEAVE_RUNS_INVENTORY_20261209.md)：运行文件、JSON指标总表、checkpoint 分类和精确清理回执。
- [R5/P2A 新域主实验结果](../ablation/ADAPT4090_RESULTS_20261209.md)：逐臂Test750汇总、协议边界与资产回收状态；[R5 Pareto图](../ablation/adapt_r5_pareto_20261209.svg) · [P2A图](../ablation/adapt_p2a_pareto_20261209.svg)。
