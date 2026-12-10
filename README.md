# CLEAVE / WEAVE

**CLEAVE 是一个闭集、目标标签驱动的图像风格迁移系统。** 高内容编辑由 `E-Core` 单步输出，强风格重绘则执行 `E→A3→P-Core`：先形成目标导向草稿，再进行流式重绘。两路共享 A0 内容编码，并由紧凑 S10B 解码。

当前 Production 为 **V35 Final**。研究重点是双核分工、条件中的选择性信息过滤，以及内容—风格权衡下的推理效率；以下六项发现分别绑定实验协议，不合并成跨数据域、参考合同或指标的全面优势。

## 六项科学发现

### 1. 目标导向草稿决定了已测 P 路径的风格响应

在固定 V35 P、调度与 `Test750 = Cross600 + Same150` 的 P1 起点干预中，`s=1` 的源 latent、解析色度匹配、E 草稿、E+A3 草稿，对应 Cross600 CSD Top-1 为 **10.17%、17.17%、66.17%、69.00%**。

相对色度起点，E 草稿提升 **49.00pp**（源簇95% CI `[45.50,52.33]`），同时 DINO-C 降 `.2033`、LPIPS 增 `.1907`；加 A3 再提升 **2.83pp**（CI `[.67,5.00]`）。

这支持该系统中目标草稿和解析起点的作用。固定旋钮的提升伴随内容变化，不能当成等内容全面优势，也不能与其他阶段收益相加。[P1 机制证据](docs/method/DUAL_CORE_TRANSPORT.md)

### 2. Q32 抑制被测二阶泄漏，仍保留可辨识的空间信息

V32 ConvNeXt 灰度特征的五类 Gram probe 为 **91.33%**；Stiefel Q32 降到 **20.67%**，接近20%随机水平，而空间布局 probe 仍为 **76.33%**。

这是表示探针的结果，不能替代 Test750 生成质量，也不支持“内容条件已移除全部风格信息”。[Q32 条件机制](docs/method/STIEFEL_QUOTIENT.md)

### 3. 紧凑解码器在相同 latent 上改变了质量权衡

P9b 固定 P8 latents 和任务的 Cross600 比较中，S10B 相对 SD-VAE decoder 在 `s=.85/1.00/1.50` 的目标 Top-1 分别 **+7.33/+12.17/+8.33pp**。`s=1` 时 DINO-C **−.01123**、DINO-S **+.00332**、LPIPS **−.00149**，各有源簇 CI。

参数由49.49M降至10.66M（**−78.5%**）；另一次独立 decoder 模块计时为 **3.43×**，不能作为 RGB 端到端加速倍率。S10B 是既有 S10 权重的独立封装，不能将同 latent 效应归因于新的蒸馏训练或 Taylor 剪枝单因素。[Decoder 谱系与证据](docs/method/SPECTRAL_DECODER.md)

### 4. Pool C 与条件配方需要区分局部收益和训练 seed

P3 报告中，`s=1.25` 的15% Pool C 相对0% self-match，Top-1 **+2.67pp**（源簇 CI `[+.50,+4.83]`），但比较两侧的训练 seed 不同。

P4 在共同 seed **20262134** 下复核 Stiefel 相对白化：`s=1` Top-1 **+6.67pp**（CI `[+4.50,+8.83]`），同时 DINO-C 低 `.0302`、LPIPS 高 `.0123`。当前15%为 Production 选择，尚无 seed 级 Pool C 独立因果矩阵。[Pool C 与条件实验](docs/method/POOL_C.md)

### 5. 双核专门化优于一个已测共享主干候选，优势因指标而异

P9e 的 `s=1` 固定点、同任务 Cross600、150源配对比较中，E+P 相对 Unified58M 的 Top-1 **+12.17pp**（95% CI `[+8.83,+15.67]`）、DINO-C `+.0827`、LPIPS `−.0902`，但 DINO-S `−.0185`。

共享主干58.04M略大于 E+P 生成参数55.67M，二者监督却并非等同。这支持当前任务和配方中的专门化选择，不是针对所有共享架构的双核定理。[P9 系统对照](docs/method/DUAL_CORE_TRANSPORT.md)

### 6. 推理加速必须同时满足端点合同与质量门

RTX 3060 final_v2 已验收的 warm、resident、RGB→RGB `compile_ps` B1 点：E `λ=.75` **169.72→112.44ms/img（1.51×）**；P `s=.72` **357.08→227.83ms/img（1.57×）**。

两个点均通过完整750任务、150源簇的非劣门；结论限于该3060编译部署合同，不与4090历史 B16 延迟或 decoder-only TRT 倍率直接比较。

V35 名义六步积分器含 midpoint 首步，实际执行7个四分支 P 调用，即28个单条件等价评估，再加1次 E，共 **29 NFE**。[效率证据与协议](docs/system/optimization/3060_DEPLOYMENT_RESULT.md)

## 模型状态与复现

**Production：V35 Final。** E 为11.13M、2,800 updates、EMA `.994`；P C2 为44.54M、3,500 updates、EMA `.996`；S10B 为10.66M。历史 P 的物理 micro 未记录，保持 unknown；示例配置不代表原始 run manifest。

**Best observed：按协议、指标和工作点分别记录。** P9e 的同任务比较中，E+P 在 Top-1、DINO-C、LPIPS 上优于已测 Unified58M，而 DINO-S 较低。R6.1 单 seed42 矩阵中，E/P 在不同 Q、Top-1 和强度轴的候选也不同；Patch-SWD-off、不同 EMA 和训练轨迹不能拼成一个“新最佳模型”。[R6.1 完整数值](docs/archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)

**Recommended next（未执行）。** 冻结候选后，用独立训练 seed 及预注册源级 holdout 复核，分报 Cross600、Same150、EMA/online、训练计算时间和阶段墙钟；未验证的早停规则不进入 Production。

训练入口是 `python train.py --config <json>`。`--check` 只检查当前代码、配置与资产合同，不证明历史 run 已被复现。

- [Production 配方](docs/training/V35_PRODUCTION.md) · [资产获取与重建边界](docs/training/ASSETS_AND_REBUILD.md) · [资产清单](docs/reproduction/ASSET_MANIFEST.md)
- [实验总览](docs/exp/EXPERIMENT_OVERVIEW.md) · [唯一实验台账](docs/exp/EXPERIMENT_LEDGER.md) · [规范化机器索引](docs/exp/data/research_experiments.json) · [负结果台账](docs/exp/negative-results/NEGATIVE_RESULTS.md)

## 评价边界

闭集主协议 `Test750` 固定为600个跨画派任务加150个同画派控制，Cross 与 Same 分列。目标分类变高不等于内容质量更好。

V36 One-shot、fresh Artist-Holdout、山水、R5-WikiArt 和 P2A-256 各有独立数据、参考及 evaluator 合同，不与 WikiArt 五类主榜混合。

R5/P2A 的完整图片、features 与 checkpoint 交付仍未全部本地回收；阶段、协议限制和缺口见[新域结果记录](docs/ablation/ADAPT4090_RESULTS_20261209.md)。

## 论文与导航

- [中文技术报告与PDF](docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.md) · [ICME 2027英文论文](icme2027/paper.tex)
- [架构](docs/architecture/README.md) · [模型](docs/model/README.md) · [方法](docs/method/README.md) · [理论](docs/theory/README.md) · [训练](docs/training/README.md) · [工程](docs/engineering/README.md)
- [研究考古与收尾基线](docs/exp/WEAVE_CLEANUP_PROGRESS_20261210.md) · [收尾任务与唯一计划](docs/exp/_consolidation/PLAN.md)
- [性能与Pareto目录](docs/performance/README.md) · [docs 全站导航](docs/README.md) · [archive 证据索引](docs/archive/README.md)

原始评测与本地未跟踪资产的存在状态以对应 manifest 为准。
