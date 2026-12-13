# WEAVE | HELIOS

WEAVE 是面向五种 WikiArt 画派的闭集图像风格迁移研究代码库。当前模型主线为 V35 派生 HELIOS 双核系统，采用 E-Core `E00_pixel4_frozen` 和 P-Core `P11_dc65_k8`。历史版本、训练臂和目录保留作研究证据，不代表当前可运行路线。

## 当前模型

| 组件 | 当前身份 | 作用 |
|---|---|---|
| E-Core | `E00_pixel4_frozen` | 高内容编辑，并生成 P-Core 的草稿起点 |
| P-Core | `P11_dc65_k8` | 从 E 草稿经 A3 起点执行更强风格重绘 |
| 条件 | A0、Q32、K8 训练条件、K1 推理均值、A3 先验 | 提供图像、结构和目标风格信息 |
| 解码 | S10B | 将仓库约定的 scaled latent 解码为 RGB |

高内容编辑走 E-only；强风格路径走 E→A3→P。A3 是起点变换，不是第三个网络。当前 P 路径使用 P11、K1 推理条件和 2B 调度；P00 是历史参考权重，不是当前深重绘模型。权重身份、论文工作点和哈希以[采纳记录](icme2027/ADOPTED_CKPT_AND_RECIPE.md)为准，训练合同以[唯一训练配方](docs/training/V35_PRODUCTION.md)为准。

## 开始使用

1. 按[安装说明](INSTALL.md)准备 NVIDIA CUDA 环境。
2. 查看[资产清单](docs/reproduction/ASSET_MANIFEST.md)，确认当前机器上的权重、源数据、缓存和裁判资产。
3. 按[训练配方](docs/training/V35_PRODUCTION.md)运行配置检查或隔离 smoke。`--check`只验证配置和可见资产，不执行训练，也不证明 CUDA 训练、完整评测或从源重建已通过。
4. 按[评测合同](docs/reproduction/EVALUATION.md)运行 E-only 或 E→A3→P 路径，并使用固定任务顺序和指定裁判报告结果。

Git checkout 不包含全部模型、数据和缓存。E00、P11 目前均有 CPU 单步 warm-start smoke 及完整恢复包写入/重载记录；这不等于 `EXACT_RESUME`，也没有验证 CUDA 训练性能。各缓存的实际验证等级见[缓存登记表](docs/reproduction/cache_registry.json)和[资产重建说明](docs/training/ASSETS_AND_REBUILD.md)。

## 研究和维护入口

- [文档总导航](docs/README.md)：当前系统、训练、评测、实验和工程文档。
- [实验总览](docs/exp/EXPERIMENT_OVERVIEW.md)、[实验台账](docs/exp/EXPERIMENT_LEDGER.md)及[负结果](docs/exp/negative-results/NEGATIVE_RESULTS.md)：研究路线与证据边界。
- [性能入口](docs/performance/README.md)：规范化指标、速度记录及图表。
- [项目收束记录](docs/engineering/PROJECT_CLOSURE.md)：已验证的维护动作、回收状态和未解决项；[清理入口](cleanup.md)只说明规则与权威收据位置。

`Test750` 固定为 Cross600 与 Same150 两组闭集开发任务，分别报告后再按协议组合，不是未触碰的泛化集。S10 只通过 `src.utils.decode_s10` 接收仓库定义的 scaled latent，缩放因子 `.18215` 和 checkpoint 自带的 PQC 各应用一次。

`icme2027/` 是冻结的投稿与证据目录，本轮维护不改稿、改图或替换提交候选。CMT 原始上传字节尚未核验，状态为 `SUBMITTED_BYTES_UNVERIFIED`。
