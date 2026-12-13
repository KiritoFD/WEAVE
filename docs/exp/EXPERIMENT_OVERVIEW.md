# WEAVE 实验总括与索引

**更新时间：2026-12-14。** 本页先给研究路线和采用状态。完整历史实验身份、训练run、工作点评估及原始来源pointer见[规范化实验台账](EXPERIMENT_LEDGER.md)和[机器索引](data/research_experiments.json)；175,106行[来源总账](WEAVE_RUNS_INVENTORY_20261209.md)是文件及JSON切片来源层，不是独立实验计数。机器空间状态以单一权威[项目收束记录](../engineering/PROJECT_CLOSURE.md)最新日期项为准。

## 一页读懂实验主线

从伪标签/Oracle监督在多协议下表现不稳定，到二阶条件泄漏和起点source-lock被定位，最终采用E/P不对称双路径：E负责内容敏感的一次编辑，E+A3为P重绘提供目标定向起点；Stiefel Q32只约束测得Gram统计，S10B在固定latent对照中有指标特定响应。Production、Best observed和Recommended next分开，不把模型参数、EMA曲线、强度档或异构协议合并成一个排行榜。

| 阶段 | 问题与结论 | 保留状态 | 权威索引 |
|---|---|---|---|
| V4–V18：监督目标与源风格锁定 | 拼贴伪标签可达性有限；直接分布/检索目标有崩塌、无操作或通用恢复偏置；单纯扩大自配对模型提高重建不等于跨风格编辑 | 具体路线判负，负结果保留；历史协议之间不直接排名 | [科学问题台账](EXPERIMENT_LEDGER.md) · [负结果与边界](negative-results/NEGATIVE_RESULTS.md) |
| V19–V26：PRISM、条件空间与开放参考 | 正交商—纤维、A3 与 Stiefel/Q32 为后续系统提供机制证据；闭集 prototype、任意单参考和内容保持是不同任务，不能把单轴 DINO-S/Top-1 提升写成全指标支配 | 作为历史研究链归档；未覆盖当前闭集生产基线 | [历史 V6–V21 汇总](../performance/MASTER_LEDGER.md) · [系统组件证据](../system/final/README.md) |
| V27–V35：闭集双核定型 | E 负责高内容编辑，旧强重绘路径走 E→A3→P C2→S10B；统一 Test750 的质量—强度工作点可复核 | **历史 V35 C2 结果；现行采用 E00 + P11 HELIOS** | [整体报告](../system/OVERALL_REPORT.md) · [系统定型](../system/final/README.md) · [V35 配方](../training/V35_PRODUCTION.md) |
| R4/R5/R6：训练和推理候选 | 多项局部工作点改变 Top-1、内容或 LPIPS 的折衷；单 seed/跨 trainer 对照不等于独立种子因果 | 保留候选和负结果作历史证据；不替代 E00/P11，也不构成本次交付训练门槛 | [R4.1 完整结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md) · [R5中期结果](../performance/protocol_comparison/r5_scratch_search_20261201/R5_INTERIM_ANALYSIS.md) · [R6.1归档](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) · [配方状态](../training/V35_PRODUCTION.md) |
| V36/V37 与 Artist-Holdout | V36 P+A3 仍是开放域 One-shot 基线；V37 指定 Reference E 续训未达到替换门槛。fresh Artist-Holdout 是独立新合同，结果不能回填为旧合同重现 | V36 保留；V37指定路线判负；fresh holdout 已完成但不证明实例笔触全面胜出 | [One-shot 总览](../one-shot/README.md) · [V37结果](../one-shot/V37_RESULTS.md) · [R3/F1证据](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json) |
| R5-WikiArt / P2A-256 新域适配 | 新域 E/P 运行从 V35 主线配方派生，采用新缓存与 P 自蒸馏 teacher；不是原 V35 checkpoint 续训 | 训练与每域9臂 Test750 评分已完成；summary 和指标已本地核对。4090端已生成13,500张图像，完整图片/features/checkpoint交付包仍未本地逐文件验收；P2A类别不平衡且y16评测路径偏离正式主线，须单列协议解释 | [新域配方](../training/ADAPTATION_R5_P2A.md) · [4090结果摘要](../ablation/ADAPT4090_RESULTS_20261209.md) |

## 运行和回收状态边界

本页中旧机器/队列时间戳均为历史现场，不代表当前活动状态。R5/P2A 与 ShanShui 结果按各自协议归档；4090/3060 当前清理与阻塞以 [项目收束记录](../engineering/PROJECT_CLOSURE.md) 最新日期小节为准。它们不改变 HELIOS 现行模型或训练合同。

## 当前配方身份

| 层级 | 当前状态 | 边界 |
|---|---|---|
| Production | HELIOS：E00 11.13M/2800/EMA .994；P11 44.54M/3500/EMA .996；S10B 10.66M | 闭集五画派；唯一 scratch 配方从随机初始化训练，不以最终权重或历史 resume 初始化 |
| Best observed | R6.1 seed42不同指标/强度有不同胜者；R5 E01/P04局部候选；它们均未替代Production | Patch-SWD、EMA和训练轨迹不同；单seed且多个分数用作筛选，不拼成一个最优模型 |
| Recommended next | 固定候选+独立训练seed+预注册source holdout；分报Cross600、Same150、optimizer时间和stage wall | 尚未执行；不是早停器，不授权替换Production |

## 采用的质量解释边界

- 当前统一闭集口径为 `Test750 = Cross600 + Same150`。All750 是同一组输出的聚合；不把 Same150 当跨风格泛化成绩。
- 强度 Top-1 变高通常伴随内容结构/感知变化。V35 的各档是质量—强度工作点，不把某一个分类率说成全面质量胜出。
- 生成端 Zero-DINO 不代表上游缓存/教师的整个数据血缘从未用 DINO；教师、特征 cache、生成网络和裁判分别描述。
- 配对 bootstrap CI 只刻画固定权重下源图/任务抽样，不替代训练 seed 方差。跨 seed、跨 trainer、跨数据、跨解码口径要分开列。
- 负结果按具体实现、预算和协议绑定。V10 零梯度等实现缺陷与修正后的实验分开；未执行、被跳过或缺原始证据的路线标 `incomplete/unknown`，不写成判负。

## 机器索引与深读路径

1. 先读本页判断主结论和当前未验收项。
2. 按科学问题读[完整实验台账](EXPERIMENT_LEDGER.md)，并用[规范化实验索引](data/research_experiments.json)、训练run、eval与coverage子表查询实体。
3. 看[负结果台账](negative-results/NEGATIVE_RESULTS.md)理解哪些结论被否定及边界。
4. 检查当前机器状态时读[消融进度](../ablation/progress.md)，检查逐行结果时读[全指标](../ablation/metrics.md)和各run的 manifests/JSON。
5. 生产配方看[V35 Production](../training/V35_PRODUCTION.md)，资产状态看[清单](../reproduction/ASSET_MANIFEST.md)；归档材料状态看[历史档案说明](../archive/README.md)。

## 当前采用结论

闭集五画派生产系统采用 **HELIOS E00 + P11**：E-Core 单独承担高内容编辑；强风格重绘使用 `E→A3→P-Core P11→S10B`。E 为 11.13M 参数、2,800 更新、后验 EMA .994；P 为 44.54M 参数、3,500 更新、后验 EMA .996；S10B 为 10.66M 参数。这是固定目标标签的五风格系统，不等于任意参考或开放域迁移。V35 C2 的下表数据保留作历史对照，不是当前权重声明。

| V35 工作点 | Cross600 DINO-C | DINO-S | 目标 CSD Top-1 | 结论 |
|---|---:|---:|---:|---|
| E λ=.50 | .8141 | .4210 | 31.67% | 内容保持强，风格变化较弱 |
| E λ=.75 | .7204 | .4671 | 45.33% | 中间编辑强度 |
| E λ=1.00 | .5675 | .5077 | 66.83% | E-only 原生编辑 |
| E→A3→P s=1.50 | .3435 | .5919 | 91.17% | 目标风格识别强，内容代价明显 |

上表是历史 V35 C2 结果，读数为 `Test750 = Cross600 + Same150` 协议中的 Cross600 工作点；它不代表 HELIOS E00/P11。高风格 Top-1 不能单独说明内容/感知质量更好。详细全指标和Same150见[整体报告](../system/OVERALL_REPORT.md)，现行配方身份见[唯一训练合同](../training/V35_PRODUCTION.md)。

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
- R4/R5/R6 的候选多在特定工作点改变内容、风格或 LPIPS 的权衡，未替换 HELIOS。R6.1 是单训练 seed 的研究矩阵；早停相关材料属于历史候选，不是本次交付训练门槛。
- V37 的指定 One-shot Reference E 续训路线未通过替换 V36 P+A3 的门槛；fresh Artist-Holdout 是不同的评测合同。

这些否定绑定于被测实现、训练数据、预算和协议，不外推为方法家族定理。每项证据及 `rejected / candidate / incomplete` 的边界见[负结果台账](negative-results/NEGATIVE_RESULTS.md)。

## 研究证据覆盖与缺口

| 来源/专题 | 已恢复范围 | 未恢复/限制 |
|---|---|---|
| V0–V11早期路线 | 10个专题族、205个带来源评测摘要点；失败、未执行路线保留；V15–V18另有评测JSON | W01–W34是专题标签、不是unique run；五份本地early archaeology文档是二手摘要而非原始run包。新增恢复的W02 scratch-5epoch指标、W01协议更正、W03 A4终止状态与W34报告级成本均链接为secondary evidence；大部分V4–V11原始报告/config/checkpoint/逐任务表缺失 |
| 表示、E/P与双核 | V21/V32 probe、V28/V32 E lineage、V34容量、V35 P1/P3/P4/P7/P9和Decoder P9b fixed-latent控制 | 部分V35唯一report是冻结/ignored run路径；PoolC P3 seed混杂；少数terminal checkpoints及完整asset graph未恢复 |
| R4/R5/R6训练动力学 | R4 queue reused/failed/planned分开；旧R5 scratch seed42；R6.1 18臂单seed和密集轨迹；R6.3计划 | optimizer/RNG原始resume不全；EMA不是seed；早停不是已验证策略 |
| One-shot与Artist-Holdout | V36/V37和fresh R3 F1：15臂、750任务、150源、38 artists | V10.1/10.2、V12/13部分仅二手总结；V36 E权重未找到；Movement类别不等同实例参考风格 |
| ShanShui、R5-WikiArt/P2A | P0 V1/V3 aggregate、V35 preview、domain recipes；四个新域core训练run、一个失败P2A E请求、18个域内评估臂已分开记录；4090端已生成13,500张图像 | ShanShui冻结路径未再读；有些config不在HEAD。P2A原图256px、训练/评测输入512px、类别不平衡且Y16 evaluator变体；完整图片/features/checkpoint交付包未本地逐文件验收 |
| 评价、效率与baseline | canonical Test750、CI单位、3060 final_v2的两个质量门控warm点、历史baseline边界 | 3060/4090不同运行合同和One-shot/Holdout/3style ShanShui/V9任务不可混排；新域基线缺同合同实现 |

canonical coverage记录6,541个JSON inventory文件，其中5,420个含被提取的状态/指标字段、1,121个没有选中字段；零source path不匹配、零重复source+pointer。来源指针原189个未验证项中，13条受控本地记录对应34个pointer/表达式：8条记录的全部表达式解析成功并在规范化索引中单独重标，另5条含7个未解析表达式，其余181条来源引用仍未验证。这是文件与字段覆盖，**不是唯一实验run覆盖率**；未选中字段不能推出JSON不可解析或无研究价值。规范化候选索引含70个实验族、213条run refs、69条checkpoint refs、367个eval workpoints及423条evidence refs；均为引用/实体候选数，不代表唯一训练run数。来源等级和ID分别见[规范化实验索引](data/research_experiments.json)、[run引用表](data/research_run_index.csv)、[评估点表](data/research_eval_index.csv)、[证据链接表](data/research_evidence.csv)、[source coverage](data/research_source_coverage.csv)。

当前研究coverage针对可访问证据的主要问题和run家族，不声称逐checkpoint/逐task完全恢复。missing raw files、ignored-only、冻结asset和二手摘要明确留在coverage/gap表。

## 权威证据导航

- [完整实验台账](EXPERIMENT_LEDGER.md)：按科学问题组织的跨版本证据。
- [负结果与边界](negative-results/NEGATIVE_RESULTS.md)：具体被否定的假设和未完成路线。
- [消融计划](../ablation/plan.md)、[进度](../ablation/progress.md)、[结论](../ablation/conclusions.md)、[全指标](../ablation/metrics.md)：当前矩阵定义与评测数据。
- [V35 Production与候选配方索引](BEST_RECIPES.md)、[训练恢复与资产说明](../training/README.md)。
- [性能台账](../performance/MASTER_LEDGER.md)：主要覆盖 V6–V21 的历史材料；不是当前 V35 榜单。
- [历史档案说明](../archive/README.md)：缺失原始报告、报告级二手证据及可追溯边界。
- [4090 runs 总账](WEAVE_RUNS_INVENTORY_20261209.md)：运行文件、JSON指标总表、checkpoint 分类和精确清理回执。
- [R5/P2A 新域主实验结果](../ablation/ADAPT4090_RESULTS_20261209.md)：逐臂Test750汇总、协议边界与资产回收状态；[R5 Pareto图](../ablation/adapt_r5_pareto_20261209.svg) · [P2A图](../ablation/adapt_p2a_pareto_20261209.svg)。


## 规范化数据与任务入口

- [规范化实验family索引](data/research_experiments.json)及[run引用表](data/research_run_index.csv)、[评估工作点表](data/research_eval_index.csv)、[证据来源表](data/research_evidence.csv)、[来源coverage](data/research_source_coverage.csv)区分研究问题、run引用、checkpoint/EMA和多强度评估。run引用不是唯一训练run；表中候选/summary/pointer仍需据identity level解读，不把指标行当训练次数。
- [canonical source inventory](data/source_inventory.csv)按HEAD状态、文件路径和来源类型列证据coverage；[旧代表索引](data/experiment_index.json)只有20条例子，保留给旧链接，不再作为完整research inventory。
