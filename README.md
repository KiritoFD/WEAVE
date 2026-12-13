# WEAVE | HELIOS

WEAVE 是五种 WikiArt 画派上的闭集图像风格迁移研究代码库。当前唯一交付主线是 V35 派生的 **HELIOS 双核系统**，由 E-Core `E00_pixel4_frozen`
与 P-Core `P11_dc65_k8` 构成。历史版本保留为实验记录，不作为当前模型或训练配方。

## 当前系统

| 角色 | 当前身份 | 用途 |
|---|---|---|
| E-Core | `E00_pixel4_frozen`，11.13M 参数，2,800 次更新，EMA β=.994 | 高内容编辑，并为 P-Core 生成目标导向草稿 |
| P-Core | `P11_dc65_k8`，44.54M 参数，3,500 次更新，EMA β=.996，`drop_content=.65` | 通过流匹配执行更强目标风格重绘 |
| 编码与条件 | 艺术微调 A0，Q32、K8/417-D、K1 均值与 A3 先验 | 将 RGB、内容结构和目标画派信息送入两个核心 |
| 解码 | S10B，10.66M 参数 | 将仓库约定的 scaled latent 解码成 RGB |

高内容强度走 E-only；需要更强目标风格时走 E→A3→P。A3 是 P 输入起点的变换，不是第三个神经网络。均衡与深重绘使用 P11、K1 均值条件和 2B 调度；P00
仅作为文档中登记的参考测速或受控消融权重。

权重身份、哈希和投稿工作点以[采纳模型记录](icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准。当前训练参数、初始化状态和 smoke
证据以[唯一训练配方](docs/training/V35_PRODUCTION.md)为准。两者职责不同，不能根据旧版本目录、历史 `best` 文件名或其它臂的指标改变当前模型身份。

## 快速开始

1. 按[安装说明](INSTALL.md)准备匹配的 NVIDIA CUDA、PyTorch 和项目依赖。
2. 通过[复现入口](REPRODUCE.md)核对权重、训练资产、源数据、裁判、任务与样本顺序。
3. 使用配方页所列的 E00 或 P11 JSON 配置运行 `python train.py --config <JSON> --check`。该命令只校验解析和资产合同，不进行训练。
4. 训练前确认当前 GPU 和输出目录，再去掉 `--check`，使用独立 run 身份执行实际 CUDA 工作。
5. 按[评测协议](docs/reproduction/EVALUATION.md)分别检查 E-only、E→A3→P 与 Test750 质量。

权重-only 初始化会创建新的 optimizer、scheduler 和随机数状态；它不能还原原有 optimizer
的精确续训。仅在完整的权重、optimizer、scheduler、RNG、sampler 和 update 状态都经过载荷验证时，才报告 exact resume。Git checkout
不包含所有模型、cache
和源数据；缺项和资产等级见[资产清单](docs/reproduction/ASSET_MANIFEST.md)，构建流程见[资产与重建说明](docs/training/ASSETS_AND_REBUILD.md)。

## 研究与结果

主评测 `Test750` 固定为 600 个 Cross600 跨画派任务和 150 个 Same150 同画派控制，两组分别报告。All750 BSS 先聚合组内结果，再按 0.8/0.2
组合。它是参与过开发的闭集协议，不是未触碰的泛化集。

论文工作点展示了不同风格强度下的内容—风格取舍：P11 在 `s=.90` 的 All750 BSS 为 .6734、Cross600 Top-1 为 84.00%；`s=1.25` 的
Cross600 Top-1 为 92.40%。不能把不同工作点合并成一个全面最优结论。其它数据域、holdout、基线和裁判的范围分别见论文采纳记录、实验总览与性能台账。

- [文档总导航](docs/README.md)：按系统、组件、训练、评测、实验和性能主题寻找当前资料。
- [实验总览](docs/exp/EXPERIMENT_OVERVIEW.md)、[实验台账](docs/exp/EXPERIMENT_LEDGER.md)和[负结果记录](docs/exp/negative-results/NEGATIVE_RESULTS.md)：研究路线、正负证据及缺口。
- [结构化实验索引](docs/exp/data/research_experiments.json)：连接实验、运行、评测与来源。
- [性能入口](docs/performance/README.md)：规范指标数据、速度记录与图表。
- S10 只经 `src.utils.decode_s10` 接收 scaled latent；`.18215` 缩放和 checkpoint 自带的 PQC 均恰好应用一次。

## 论文与维护

`icme2027/` 是冻结的投稿构建和证据目录；本轮工程维护不改动其中的论文、图表或已提交候选。CMT 上传的原始 PDF/ZIP 字节尚未核验，状态为
`SUBMITTED_BYTES_UNVERIFIED`。

[维护与退役入口](cleanup.md)指向稳定资产纪律和实际回收收据。每卷的空间变化、训练与缓存验证、批次回执和未解决风险记录在[项目收束报告](docs/engineering/PROJECT_CLOSURE.md)。独立的
Shan-shui、DiT、One-shot 项目、原始数据、活动任务与共享模型资产不属于历史 WEAVE 退役对象。
