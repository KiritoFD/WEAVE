# V35 训练入口与参数映射

> 实现说明：V35 JSON 训练入口及 E/P trainer contract。R5 矩阵额外覆盖其注册臂的参数；运行时必须以 resolved config 和 manifest 为准。

## R6.1 单卡消融扩展（2026-12-03）

R6.1 沿用 `python train.py --config <json>` 与 P/E trainer 主路径；运行态配置与训练代码仍在 `src/train/`、`src/train/core/`。`configs/training/r6_1_zero_copy.json` 定义 18 个 seed 42 随机初始化 arms：P 有效 batch/micro 为 256/128，E 为 96/32、pixel micro 为 4。P 的 Y16 分母对照与 E-Core 的 2,000/2,800/4,000-update 独立余弦周期各自展开为 arms，不从另一 arm 的最终权重接着跑。

R6.1 可选固定 micro P EMA 存档由 `archive_checkpoints=true` 显式开关控制，刷新每个 optimizer interval 时另存用于推理的 numbered checkpoint，不能充当 optimizer/RNG resume；运行态继续使用训练 runner 的 full resume bundle。`configs/training/r6_1_p256_trial.json` 固定 P111、effective batch 256、micro 256 的对照；`configs/training/r6_1_checkpoint_curve.json` 是隔离的 checkpoint quality-curve evaluator 配置，输出不能覆盖正式 run。

`torch.compile(mode=model)` 经 `R6ProfileWindow` 可选地对指定 steady-update 窗口采集 profiler trace、H2D/D2H bytes、CUDA sync events 与平均 CUDA event 时间。该窗口由 `R6_PROFILE_DIR/START/STEPS` 环境变量启用，要求 CUDA；它仍是需要设备复测的性能诊断工具。R6 config 的 `zero_copy` 标志不作为全程 0 H2D/0 D2H 实证。端点评估与 checkpoint 曲线用已冻结的 V35 Test750/S10 protocol；结果与状态范围见[实验报告](../CLEAVE_R6.1_RESULTS_20261203.md)、[早停证据与验证计划](../CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md)。

## 命令

```powershell
python train.py --config configs/training/p_core_v35.json --check
python train.py --config configs/training/p_core_v35.json
python train.py --config configs/training/e_core_v35.json --check
python train.py --config configs/training/e_core_v35.json
```

修改 JSON 中的 `p` 或 `e` 字段即可调整对应训练参数。若一次按 E 再 P 训练，将 `cores` 改成 `["E", "P"]`；共享 `run_name` 和输出目录，分别存于 `e/` 与 `p/`。

## P-Core

- 通过稳定入口 `src.train.core.p_core.train_pcore_v35` 调用原始训练循环（历史 `train_pcore_v34` 名称保留为兼容别名），`base_dim=208`、`cond_dim=384`、K8、无 adapter、`analytic_mode=A0`。
- 从随机 step 0 初始化；P 的 C2 checkpoint 路径不属于此接口。C2 是已训练最终基线，不会被当作训练初始化。训练不进入 R4 optimizer、burn-in 或 continuation 分支。
- 关键 JSON 参数 `p`：更新数、AdamW 学习率/betas/weight decay、全局 batch、microbatch、warmup、最低学习率、EMA、clip norm 和随机种子偏移。
- 原始目标与采样不变：每批默认 109 个五风格真实自配对 + 19 个 Pool C 真实端点，Pseudo-Huber velocity、Y16 与可开关的稀疏高 tau Patch-SWD；24GB 4090 默认 micro 64×2。JSON `micro` 可显式覆盖 microbatch，`null` 采用自动显存策略。SWD-off 消融使用 `configs/training/p_core_v35_swd_off.json`，其余配方不变。

## E-Core

- 直接调用 `src.train.core.e_core.train_ecore_nodino` 原始 GAN 训练循环，网络结构、V22 teacher pool 2-tier supervision、S10/VGG/ConvNeXt 及结构目标沿用 V35 原配方。
- 原版基础参数：2,800 updates，batch 96、micro 32、pixel micro 4；AdamW G 为 4.5e-4、betas 0.5/0.99、weight decay 1.5e-4；EMA 0.994。D 为 AdamW 2e-4、betas 0.5/0.99、weight decay 1e-4。学习率 150 步 warmup 后 cosine 到初始率的 0.08；latent/global clip 1.5，D clip 2.0；RGB/结构辅助权重 0.38，对抗项最高 0.05，从 step 350 经 300 步渐入。
- `e` 区块逐项覆盖这些原始参数。E 从现役初始化流程开始：V32 raw_stats/priors；optimizer、teacher sampling、loss 和判别器都在同一 trainer 内初始化。

## 预检与归档

`--check` 核对当前分支实际使用的缓存、pool 字段及 trainer callable signature；不创建 CUDA context，也不检查未使用的 C2 P checkpoint。SWD-off 的训练预检不要求 S10/VGG/ConvNeXt critic 权重；若启用 test750 评测，仍会检查其实际使用的 S10 解码器。训练目录保存原始 JSON、effective JSON、资产列表、状态和 E/P 结果；最终 checkpoint 与 resume 文件保存在核心训练输出树内。重复的 `run_name` 通过锁与已有状态检查拒绝覆盖。
