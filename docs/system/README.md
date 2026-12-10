# System｜CLEAVE 双核交付与证据总账

> 本页汇总 V35 P8/P9 冻结交付及历史系统证据：闭集五画派，推理不依赖 DINO，纯前向。E/P 是两个独立训练的专门化模型，不是44M单核，也不要求每个请求执行两核。当前研究消融见[计划](../ablation/plan.md)与[进度](../ablation/progress.md)；新候选不自动替换生产权重。

**整体结果入口**：[2026-11-28 整体实验报告](OVERALL_REPORT.md)，统一列出闭集、One-shot、Cross600/All750及部署证据与限制。

## 1. 组件与运行路径

~~~text
RGB source -> A0 encoder + Conditioning
                       |
                       v
                  E-Core (11.13M)
                  /             \
     high-content                 A3 + P-Core (44.54M)
                  \             /
                    S10B (10.66M) -> RGB
~~~

| 模块 | 参数 | 权威说明 |
|---|---:|---|
| E | 11.13M | [单步编辑](final/01_E_CORE.md) |
| P | 44.54M | [条件重绘/A3/CFG](final/02_P_CORE.md) |
| A3 | 0 | P起点，不是额外模型 |
| S10B | 10.66M | [Decoder合同](final/03_SYSTEM_AND_REPRODUCTION.md) |
| A0 + ConvNeXt | 34.16M + 12.35M | [A0 Encoder](../model/README.md#a0-encoder) · [Conditioning合同](final/03_SYSTEM_AND_REPRODUCTION.md) |
| 生成+解码 | 66.33M | E+P+S10 |
| 完整常驻 | 112.84M | 含公共编码器 |

E-only 高内容端生成只需11.13M E（另需公共编码器和 S10）；不加载 P 时活跃参数相应减少。P 路径用 E 草稿（s/tau不同，纯噪配置可跳过草稿的实际计算需实现并验收）。不要把生成参数、全链路参数和每步等价 NFE 混写。

## 2. 完整质量—效率谱

C/S 为 DINO-C/DINO-S Max，Top-1 为 CSD 画派判别。E 原生和 E+A3 分开；P8/P9a 的实测点如下。

| 路径 | 档位 | C | S | Top-1 |
|---|---|---:|---:|---:|
| E 原生 | l025 | .9166 | .3907 | 2.33% |
| E 原生 | l050 | .8141 | .4210 | 31.67% |
| E 原生 | l075 | .7204 | .4671 | 45.33% |
| E 原生 | l100 | .5675 | .5077 | 66.83% |
| E+A3 | l050 | .8086 | .4274 | 31.50% |
| E+A3 | l055 | .7792 | .4433 | 38.83% |
| E+A3 | l060 | .7684 | .4483 | 39.83% |
| E→P | s060 | .7813 | .4636 | 38.83% |
| E→P | s065 | .7443 | .4831 | 47.83% |
| E→P | s072 | .7133 | .5002 | 51.33% |
| E→P | s085 | .6514 | .5261 | 57.83% |
| E→P | s100 | .5502 | .5597 | 69.67% |
| E→P | s125 | .4678 | .5749 | 80.83% |
| E→P | s150 | .3435 | .5919 | 91.17% |

P9a 补齐高内容实测点，严格区间内插而非外推：

| C | V35 S | ΔS vs V32 | Top-1 |
|---|---:|---:|---:|
| .50 | .5690 | +.0092 | 76.47% |
| .61 | .5398 | +.0160 | 62.67% |
| .70 | .5053 | +.0245 | 53.57% |
| .75 | .4801 | +.0130 | 46.44% |

StyleGallery 历史 .6113 C/.5604 S/52.50% Top-1；CLEAVE 在同内容近邻领先约10pp分类，但 S 仍差约.021，闭集与任意参考任务亦不同。不能声称全面支配。极高内容区不能只画 P 曲线，参见[联合前沿](../performance/figures/cleave_pareto_triptych.svg)。

历史4090已加载未缓存 RGB→RGB：V32 E B1 41.68ms/B16 30.20ms/img；P8 完整 P B1 108.7ms/B16 69.82ms/img，峰值 allocated .83/6.52GiB。P8 B16 阶段计时混入 synchronize，名义6步 ledger 少计首步中点 NFE；不称进程冷启动。3060 双路径测速与质量门控已完成，见下方部署结果；该轮实测为7次四分支P调用，加E共29次条件等价评估。

## 3. 四条主要因果证据

| 主张 | 严格对照结果 | 边界 |
|---|---|---|
| Stiefel | Gram 95.67→20.67%；双种子 s100 +4.83/+6.67pp vs 白化 | 空间信息仍有泄漏，高内容等 C 收益很小 |
| E 路由 | s100 正确 P 条件下纠正草稿 +65.33pp；正确草稿下纠正 P +16pp | 半噪调度的简单效应，非全局必然 |
| A3/容量 | 固定44M A3 +.0086 S@s100；同配方扩容 s150 76→91.17% | 不混加不同实验收益 |
| S10B | 统一 P8 latent s100 +12.17pp；P2解码3.43×，参数−78.5% | 部分 C 下降；频谱机制为实证解释 |

P9e 等规模对照：Unified58M（58.04M 单 Flow）vs E+P（55.67M）；C=.50 S/Top-1 .5612/55.63% vs .5690/76.47%；s150 74.67% vs 91.17%；自草稿最高内容 C=.5419，速度≥75.09 vs69.82ms/img。支持当前任务专门化策略；因 E 的训练监督不同，不证明所有共享多任务网络都失败。

## 4. 协议、复现边界与当前任务

- test750 固定 Cross600+Same150，全部正式结果报告无 Same 旁路。冻结独立裁判；DINO-S Max 为目标画派库相似度，不是单参考忠实度。聚类配对 bootstrap 以源图为簇。
- s=0 精确 latent 恒等，P6 同重建参照 pixel max_err=0；tau0=0 A3 不变量。P9 E/P 交界 RMSE=.1935，大于内部 .033–.088，尚不能声称视觉平滑；另做固定输出过渡实验，不污染正式速度评测。
- Holdout-750 与训练/测试无作品重叠，但146/150源图、143/150参考图画家已见。s085 两训练种子 C=.6831/.6819、S=.5324/.5333、Top-1=58.50/58.17%。不是严格画家 OOD。P6 用 train_calib_300，A3/训练时长曾参考 test750。
- 当前锁定：C2 EMA step3500，ECore_NoDINO，S10B，A3=(1,1)，ws_mul=1,wc_mul=1.2,dtau0=-.05,6名义步。资产与 hash 见 [cleanup](../../cleanup.md)。训练/生成入口为 [exp/v35_final](../../exp/v35_final/)；V29 P 主干与V32 E训练器的本地工作副本路径为`exp/v29_biglittle/pcore_model.py`、`exp/v32_nodino/train_ecore_nodino.py`，新克隆和跨机复现前须核对这些代码是否进入提交及其依赖manifest。
- **3060 纯 PyTorch 固定形状优化与全量门控已完成**：[RTX 3060 优化总报告](optimization/RESULTS.md)（[Profile](optimization/PROFILE.md) · [优化与消融](optimization/OPTIMIZATION.md) · [部署结果](optimization/3060_DEPLOYMENT_RESULT.md) · 方案来源 [3060_PROFILE_OPTIMIZATION.md](3060_PROFILE_OPTIMIZATION.md)）。核心结论：`E-only` Host E2E 从 `6.92 -> 12.31 img/s`（`B=2`，`1.86x`），`E→P` 从 `3.10 -> 5.49 img/s`（`B=4`，`1.77x`）。`Optimized` 六档通过全量 `test750` 配对非劣性门控；可选 `Fast-5` 为 `6.51 img/s`，但 `s100` 的严格 Same150 CI 判为不确定，不能概括为 Fast 全档通过。One-shot 单独研发。
- **3060 R6 纯 latent 因子消融与六档步数复核已完成**：[R6 结果与图](optimization/3060_R6_LATENT_RESULTS.md)。四臂各训练 2,800 步，56 份完整 Test750 评测；Haar 加权有明确内容—风格取舍。固定 V35 的四步在六档中五档通过非劣门，1.25 由五步补测通过；生产默认未改变。
- **超参数与优化器专项**：[训练调参优先级与 Muon 评估](optimization/training/HYPERPARAMETERS_AND_MUON.md)：核对闭集/开放域配方、监督与梯度证据，给出待验证的局部候选及公平对照；当前保留 AdamW，权重继续冻结。
- **3060 第一阶段训练定型（已停止）**：[执行计划与状态](optimization/training/STAGE1_PLAN.md) 记录用户要求停止、worker 退出和任务注销。S0 审计已完成，S1 首个锚点只保留了生成结果，正式 E/P 训练未开始；不自动恢复，也不再写成等待 Qwen/F7 后启动。
- **4090 R4.1 训练优化探索（已归档）**：[执行设计与历史快照](optimization/training/R4_1_IMPLEMENTATION.md) · [完整结果](../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)。最终状态`COMPLETE_WITH_GAPS`；11月29日RUNNING/PENDING状态只作历史快照，完整矩阵有未实现/失败臂，不表示当前远端仍在跑或已经全面超过原版。
- **现役 Final 训练配方与资产生产链**：[唯一V35 Production配方](../training/V35_PRODUCTION.md)。E/P机制和上游资产生产证据见各组件交接及[资产重建边界](../training/ASSETS_AND_REBUILD.md)。
- **JSON 驱动的 V35 训练入口**：[入口与配置说明](../archive/historical/operations/1130/README.md)，命令统一为 `python train.py --config <json>`；历史阶段脚本仍用于对应归档实验复现。
- **4090 R5 训练速度审计**：[SWD-off 范围、单臂实测时间和热路径瓶颈](optimization/training/R5_TRAINING_COST.md)。
- **当前 A/B/C 消融**：[计划](../ablation/plan.md) · [进度](../ablation/progress.md) · [结论](../ablation/conclusions.md) · [训练合同与恢复记录](../ablation/training_contract.md)。历史大 batch 与新小 batch 结果分列，训练完成不等于质量验收。
- **仓库代码与文档维护**：[工程导航](../engineering/README.md)与[维护与探查计划](maintenance/PLAN.md)记录工程事项；消融运行与验收由上述专用文档维护。本地整理不覆盖运行中远端源码、配置或 manifest。

本 checkout 的系统与资产入口：[整体实验报告](OVERALL_REPORT.md) · [Final 专家交接](final/README.md) · [资产与复现条件](../reproduction/ASSET_MANIFEST.md)。原始 `V35_FINAL_REPORT.md`、`EXPERT_OPTIMIZATION_DOSSIER.md`、`data/p8_final_report.json` 和 `data/p9_paper_audit_report.json` 不在本 checkout 的 `docs/archive/historical/v35/` 中；其历史位置可从[归档前 Git 快照](https://github.com/KiritoFD/WEAVE/tree/0e314629099b18d7f4a91ec4ca69507549eb279f/docs/v35)查阅，本次未核验远端快照内容。
