# HELIOS 复现入口

本页是当前 V35 派生 HELIOS 系统的复现入口。冻结论文文件位于 `icme2027/`；尚未拿到 CMT 原始上传字节，投稿文件状态为
`SUBMITTED_BYTES_UNVERIFIED`。本维护工作不替换或修改投稿材料。

## 复现目标与边界

当前闭集主线由 E-Core `E00_pixel4_frozen` 与 P-Core `P11_dc65_k8` 组成，另需 A0、条件资产、S10B 及阶段对应的冻结训练特征。E-only
用于高内容编辑；强风格路径为 E→A3→P，P11 使用 K1 推理条件和 2B 调度。权重
SHA、使用档位和完整配方见[最终采纳记录](icme2027/ADOPTED_CKPT_AND_RECIPE.md)及[唯一训练合同](docs/training/V35_PRODUCTION.md)。

Git checkout 不包含所有模型、源数据、训练状态和忽略的 cache。复现状态区分
`EXACT_RESUME`、`WARM_START_VERIFIED`、`LOAD_ONLY`、`BLOCKED`；只有完整
online/EMA、optimizer、scheduler、RNG、sampler 与 step 状态都能核对时才称 exact resume。EMA-only
权重只能推理或初始化，不能伪装成原 optimizer 的续训。

## 执行顺序

1. 建立符合目标机器的 CUDA 环境，见[安装说明](INSTALL.md)。记录代码 commit、Python/PyTorch/CUDA 版本、GPU 与依赖 lock。
2. 阅读[资产清单](docs/reproduction/ASSET_MANIFEST.md)，确认权重身份、训练状态、cache、原图、裁判和 task/reference manifest
   的来源、路径与状态。按[资产重建合同](docs/training/ASSETS_AND_REBUILD.md)获取或重建缺失依赖，不从历史 archive 隐式 fallback。
3. 核对 E00/P11 权重和配置。分别运行配方中登记的 `--check`、load、warm-start/resume smoke；smoke 使用独立输出目录，不覆盖 canonical
   权重。
4. 按配方启动 E00 或 P11 的新训练。warm-start 从已采纳权重载入模型参数，创建新 optimizer/scheduler/seed 与 run identity；exact
   resume 仅用于经完整 payload 验证的恢复包。
5. 按[评测协议](docs/reproduction/EVALUATION.md)分别验证 E-only 与 E→A3→P。小样本图用于接口 smoke；正式质量结果必须使用冻结的 750
   项顺序和裁判，并报告 Cross600、Same150 与 All750 聚合。

## 当前任务与指标

`Test750` 固定为 600 个 Cross600 跨画派任务与 150 个 Same150 同画派控制。Same150 必须执行真实模型路径，不得用恒等输出旁路。All750 BSS
先聚合两个任务组再按 0.8/0.2 加权。该协议是调参所用闭集评测，不是未触碰的泛化集。独立 Holdout 的画家重叠和其他限制见评测合同。

S10 解码接收仓库格式的 scaled latent。通过 `src.utils.decode_s10` 统一解码，缩放因子 `.18215` 只由函数内部处理一次；decoder
checkpoint 自带 PQC，PQC 只应用一次。不要用 SD-VAE decoder 替代最终 S10B 评测路径。

## 指令入口

- 环境：[`INSTALL.md`](INSTALL.md)
- 当前 E/P 配方、训练状态、smoke 命令：[`docs/training/V35_PRODUCTION.md`](docs/training/V35_PRODUCTION.md)
- 资产获取、缓存构建和已知不可重建项：[`docs/training/ASSETS_AND_REBUILD.md`](docs/training/ASSETS_AND_REBUILD.md)
- 资产身份与机器落点：[`docs/reproduction/ASSET_MANIFEST.md`](docs/reproduction/ASSET_MANIFEST.md)
- 推理/正式指标命令和协议：[`docs/reproduction/EVALUATION.md`](docs/reproduction/EVALUATION.md)
- 模型组成及算法边界：[`docs/model/README.md`](docs/model/README.md)
- 投稿 checkpoint 和论文工作点：[`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](icme2027/ADOPTED_CKPT_AND_RECIPE.md)

旧 D5-512 epoch-4 论文期复现方案与当前 HELIOS/Test750/S10
路径属于不同协议，不应混用。历史实验按[实验总览](docs/exp/EXPERIMENT_OVERVIEW.md)、[实验台账](docs/exp/EXPERIMENT_LEDGER.md)中的配方和复现等级执行。
