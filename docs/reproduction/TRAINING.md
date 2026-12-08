# 训练复现

训练权重身份和完整超参数以[最佳配方](../exp/BEST_RECIPES.md)为唯一摘要入口。本页记录当前统一 JSON parser 的调用方式、校验路径和无法仅靠 Git checkout 复现的资产。

## 1. 正式配方身份

当前正式闭集权重是 V35 Final：

| Core | checkpoint | step/update | 参数 | 被采纳权重 |
|---|---|---:|---:|---|
| E-Core | `runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` | 2800 | 11,131,268 | EMA 0.994 |
| P-Core | `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` | 3500 | 44,540,532 | EMA 0.996 |
| Decoder | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | separate decoder training | body 10,657,923 + PQC 20 | 固定权重 |

E checkpoint 带 EMA、417-D E style stats 和先验；P checkpoint 带 EMA、配置和最终 step。它们是最终推理权重，不含足够的 online/optimizer/scheduler/RNG/sampler 状态以在原训练点无缝恢复。R6.1 和 R6.3 不能覆盖此生产身份；候选/计划细节见[最佳配方](../exp/BEST_RECIPES.md)和[R6.1 证据](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)。

## 2. 仓库 CLI

[`train.py`](../../train.py) 转发到 [`src.train.parser`](../../src/train/parser.py)。当前单请求 schema_version=1，配置严格解析为 `TrainingRequest`, `ECoreConfig`, `PCoreConfig`, `AssetPaths` dataclass。未知字段会失败。必须使用 `--config` 或别名 `--json` 指向 JSON。`--check` 会检查必需资产路径和 trainer callable contract，不训练模型；`--plan-only`、`--only` 只适用于 R5/R6 矩阵；`--smoke-steps N` 创建独立 smoke 输出目录且关闭评价，不能代替正式训练或质量验收。

当前的 E/P JSON 由 `TrainingRequest.from_dict` 解析，`--check` 会走 `validate_assets` 和 `validate_contract`，不更新参数。本机只读预检输出 `READY`，绑定的 trainer 是 `src.train.core.e_core.train_ecore_nodino` 与 `src.train.core.p_core.train_pcore_v35`，并已逐项核验所需 cache 和配置资产路径存在：

```powershell
python train.py --config configs/training/e_core_v35.json --check
python train.py --config configs/training/p_core_v35.json --check
```

移除 `--check` 才会调用 CUDA trainer 并执行配置中的训练/evaluation：

```powershell
python train.py --config configs/training/e_core_v35.json
python train.py --config configs/training/p_core_v35.json
```

这两个 JSON 分别向当前 E/P trainer 提供 V35 参数，但文件内 `run_name` 为 `v35_e_example` / `v35_p_example`，而且 `scratch` 默认为 false。它们并不绑定论文历史运行的全部随机数、源码、pool lineage、optimizer 轨迹和 GPU micro 取值，不应宣称能逐字节重建生产 checkpoint。完整字段见 [最佳配方](../exp/BEST_RECIPES.md)。R6.1 JSON 使用另一种 matrix parser，展开成 18 个 seed42 损失、batch、步数和 EMA 候选臂；它是研究消融矩阵，并非 V35 Production 配方。

单个新 scratch request 在启训前会写入请求摘要、配置 SHA、源码列表和资产 provenance。R6.1 zero-copy 分支不做资产 hash provenance，其协议对此有明确例外，不能把它说成与普通 scratch digest 同等封存。

## 3. R5/基础 scratch 资产检查

普通 E scratch 需要：

- `runs/v18/cache/ccf_pool_cache.pt` 的 V18 训练和结构 latent cache。
- `runs/v32_nodino/cache/cnx_stiefel_cache.pt` 的训练 Q32。
- `runs/v28_unified/pools/pool_V22_clean.pt` 的 E 训练 teacher pairs。
- VGG16、ConvNeXt Tiny、S10 decoder 训练桥接资产。
- 当 `scratch && evaluate` 时，还需 `runs/v18/cache/test750_struct_cache.pt`。

普通 P scratch 需要：

- `ccf_pool_cache.pt`、CNX Stiefel cache 和 `k8_cnx417_bank.pt`。
- `runs/v28_unified/pools/pool_C.pt`。
- 评价时需要 E-Core checkpoint、S10 和 `test750_struct_cache.pt`。
- `disable_s10_swd=false` 时另需 S10、VGG16 和 ConvNeXt 特征权重。

`runs/v20/cache/core_knn_bank.pt` 当前缺失，但它不是 R5 运行时直接读取的资产。现有 Stiefel、K8 bank、E stats cache 齐全，因而已验证的 R5 加载路径不触发 upstream rebuild；若要重建这些输出，`build_or_load_cnx_assets` 会访问 core KNN bank。缺失 KNN 限制 cache 重建，不阻止复用现成 cache 训练。不要在 CPU 上伪造 Q32/K8 或从模型 checkpoint 猜索引。实现边界见 [`build_cnx_assets.py`](../../exp/v32_nodino/build_cnx_assets.py)。

配置路径按 `paths.py` 约定处理。仓库内相对路径相对 `WEAVE_ROOT`，`@asset/...` 相对 `WEAVE_ASSET_ROOT`，未设置时分别是仓库和仓库父目录。ConvNeXt/VGG 输入可用 `@weights/name` 在 `WEAVE_EVAL_CACHE_ROOT/torch/hub/checkpoints/` 与 `TORCH_HOME/hub/checkpoints/` 查找。

## 4. R6.1 矩阵入口

已训练研究候选配置为 [`r6_1_zero_copy.json`](../../configs/training/r6_1_zero_copy.json)，其 `kind` 为 `r6_1_matrix`。只读展开计划：

```powershell
python train.py --config configs/training/r6_1_zero_copy.json --plan-only
```

`--plan-only` 会写出解析后的 `resolved_plan.json`，只检查 schema 并展开 matrix arms，不检查 GPU 质量证据。移除 `--plan-only` 和 `--check` 会运行所有 enabled arms 及完整 JSON 配置中的 evaluation：

```powershell
python train.py --config configs/training/r6_1_zero_copy.json
```

该命令会启动 CUDA 训练和全量评测，不能用来做文档或资产可用性检查，也不能填补原 R6.1 checkpoint 曲线缺测点。执行生产配方与训练 R6.1 消融矩阵是两种不同运行身份。

## 5. Pool C 对照的训练 seed 边界

P3 Pool C 的 Q0/Q3 数值不是同 seed 的配方消融。Q0 是 Stiefel+15% Pool C，复用 C2 checkpoint，训练 seed 为 **20261334**；Q3 是 Stiefel+0% Pool C self-match 重训，seed 为 **20261135**。按 0%→15% 的方向，s=1.25 Cross600 CSD Top-1 从 **78.17%** 到 **80.83%**（+2.67pp，图像 source-cluster paired CI `[+0.50,+4.83]`），s=1.50 从 **88.83%** 到 **91.83%**（+3.00pp），Same150 s=1.50 从 **94.00%** 到 **98.00%**。这些 CI 量化评价任务/源图抽样，不估计训练 seed 变异。因此可称为跨训练 seed 的已观察差值，不可解释成严格隔离 Pool C 因果效应。

P3 的 Q0/Q1 Stiefel/白化比较同样跨训练 seed；P4 的 R0/R1 则共同使用 **20262134**，两臂均保留 15% Pool C，提供同 seed 的归一化方向复核。它不能补成 P3 Pool C 的同 seed 对照，也不能把图像级 CI 扩张为训练 seed CI。详细来源在[P-Core 权威研究记录](../system/final/02_P_CORE.md)与[P3/P4 训练臂实现](../../exp/v35_final/p3_p4_retrain.py)。

## 6. 数据及续训边界

V18 latent pool 当前是 4400 个训练项目，并含 300 个 holdout 项。V22 clean E teacher pool 有 7500 训练 pair。Pool C 有 1200 个真实目标 latent、真实图索引、Y64 和历史特征。它们由已有 cache 路径提供，不代表从原始作品开始重建教师、过滤索引和生成池的完整过程都封装在本训练 JSON 中。

当前生产训练程序可以按配置路径加载已有检查点或从 scratch 运行 R5/R6 配方，但代码/schema可加载不表示数据可独立从远端获取或完整科研血缘随 Git 克隆。逐文件 presence、大小、SHA、被忽略目录风险和外部权重目录见[资产清单](ASSET_MANIFEST.md)。

如果需要可靠断点续训，新 run 必须保留原配置、online 和 EMA 参数、optimizer、scheduler、每种 RNG、采样状态、更新号、源码与资产 hashes。已导出的 E/P 生产 EMA 不提供这些 resume 字段。
