# R5 scratch JSON 训练矩阵

速度、资源开销、SWD-off 的准确范围及代码级瓶颈审计见 [R5 4090 训练速度与开销审计](R5_TRAINING_COST.md)。

> 2026-12-01 接口文档快照：本文记录本地JSON入口、已记录的配置与smoke边界，不报告R5正式训练的实时进度。矩阵是否启动、每臂是否完成及最终指标须由对应运行manifest、checkpoint和完整评测文件确认。`train.py`、`src/train/`和`configs/training/`当前在本地工作区，待独立代码提交整合。

R5 使用仓库根入口 `train.py --json`。配置写在 r5_matrix.json（`configs/training/r5_matrix.json`，本地工作副本），训练配方依据 [R5.1 计划](../../../../CLEAVE_R5.1_SCRATCH_4090_16H.md)。先运行配置展开、资产检查和独立 smoke；本文提供完整队列的调用方式，不表示完整矩阵已经启动或通过质量验收。

```bash
python train.py --json configs/training/r5_matrix.json --plan-only
python train.py --json configs/training/r5_matrix.json --check
python train.py --json configs/training/r5_matrix.json --only P00 --smoke-steps 2
python train.py --json configs/training/r5_matrix.json --only E00 --smoke-steps 2
```

同一入口可运行单臂或整个矩阵。完成 smoke 后正式运行时去掉 `--smoke-steps`；执行全部臂时也去掉 `--only`。矩阵按 JSON 中的顺序串行，每臂使用独立目录；再次执行同一配置会跳过已有完成臂并从该臂自己的 checkpoint 恢复。配置或训练合同改变时应使用新的 `run_name`，不要复用旧输出覆盖结果。

## 默认矩阵与用户决策

本轮主矩阵对 P-Core 与 E-Core 全部关闭 SWD。P 关闭稀疏高 t 的 S10/VGG/ConvNeXt SWD 分支；E 的 `disable_patch_swd: true` 只关闭像素损失中的 VGG 与 ConvNeXt 切片 Wasserstein 项。E 的 Oklab/VGG 矩匹配独立由 `disable_moment_matching` 控制（默认 false），判别器 VGG 特征头独立由 `include_vgg_discriminator` 控制（默认 true）。训练代码不再用 Patch-SWD 开关隐式删除矩匹配或判别器 VGG 路径。旧 JSON 的 `disable_swd` 仍作为 Patch-SWD 兼容别名读取；新配置应使用 `disable_patch_swd`。

| 核心 | 注册臂 | 实际变化 |
|---|---|---|
| P | P00 | seed42、3500 updates、SWD-off 控制；batch384、micro64（4090 已做两步 smoke） |
| P | P01 | 相对 P00，仅 Y16 从 micro 分母改为全 batch 分母 |
| P | P04 / P05 | 相对 P00，整条 LR 曲线为 .5× / 1.5× |
| P | P06 | Muon 延后；本轮不训练、不占 4090 时间 |
| P | P2500 / P5000 | 相对 P00，仅完整训练周期与余弦 horizon 改为 2500 / 5000 |
| E | E00 | seed42、2800 G updates、原配方控制；batch192、micro32；Patch-SWD-off，矩匹配保留，判别器六头保留 |
| E | E01 / E02 | 只改 G peak LR 为 3e-4 / 6e-4，D 不变；两个固定step0臂均执行 test750 |
| E | E03 | 只改 G beta1 为 .9，D 不变 |
| E | E04 | 只改 D peak LR 为 1e-4，G 不变 |
| E | E05 | Muon 延后；本轮不训练、不占 4090 时间 |
| E | E2000 / E4000 | 相对 E00，仅完整训练周期与余弦 horizon 改为 2000 / 4000 |
| E | E06 | 只将 moment/VGG-SWD/CNX-SWD 风格子项乘 1.3；排在周期臂之后 |

主配置注册 19 个 ID：14 个启用、2 个因 SWD-off 变成无效对照而显式跳过，P06/E05 因用户决定推迟 Muon 而显式跳过；其余 14 个 AdamW 臂可执行。P02、P03、P07 显式禁用并保留原因：SWD 关闭后它们分别与 P00、P01 重复，或改变 inactive 分支的梯度比例而无效。因此默认队列不再声称完成原 SWD 抽样 2×2 析因。原计划的 SWD-on 四臂保存在独立的 r5_p_swd_factorial.json（`configs/training/r5_p_swd_factorial.json`，本地工作副本），只有显式指定该文件才会执行。

P04/P05 在当前配置中预先固定 P00 为保守父配方，没有自动从结果选择 B*。`extends` 仅继承 JSON 参数；所有正式臂仍从同核共享的未训练 step0 开始，禁止继承父臂的训练权重。P00/P01 使用 `batch_size: 384, micro: 64`；E 使用 `batch_size: 192, micro: 32`。该组增大 batch 的两步 GPU smoke 已在 4090 通过，P micro128 会 OOM，因此继续固定 micro64。旧配置的峰值显存记录约 13.1 GiB（P）、15.4 GiB（E）；增大 batch 后应以新队列实时实测为准。若 micro 等于有效 batch，两种 Y16 分母会退化成同一公式。

## 配置方式

`defaults.p`、`defaults.e`、`defaults.assets` 定义共同参数，`arms[].config` 只覆盖该臂的变化项。每个臂具有唯一 `id`、`core`，可用 `extends` 继承同核配方，以 `depends_on` 表达前置结果；`enabled: false` 必须给出 `skip_reason`。不支持的字段在开始训练前报错。

例如增加 P 学习率与独立训练周期对照，只需在 `arms` 添加：

```json
{
  "id": "P_lr2e4_5000",
  "core": "P",
  "extends": "P00",
  "config": {
    "lr": 0.0002,
    "min_lr": 0.000013333333333333334,
    "updates": 5000
  },
  "enabled": true,
  "notes": "Independent seed42 scratch run; LR curve scaled by 2/3."
}
```

P 的峰值与末端 LR 同比例修改；E 使用 `min_lr_ratio: .08`。`updates` 是该独立臂的完整余弦周期，P00 的 step2500 checkpoint 不能冒充 P2500，E4000 的中途 step2800 checkpoint 也不能冒充 E00。

在 bash 中分批提交仍使用同一入口：

```bash
for arm in P00 P01 P04 P05 P5000 P2500; do
  python train.py --json configs/training/r5_matrix.json --only "$arm" || exit "$?"
done
```

不要同时对同一张 4090 启动多个循环。完整队列直接使用 `python train.py --json configs/training/r5_matrix.json`；无需额外生成 Python 启动脚本。

## 初始化、EMA 与评价

seed42 为根。P 和 E 分别共享自己的随机 step0，E 同时重建 G/D；生产 E/P checkpoint 只供独立评价或固定另一核使用。resume 仅接受同一臂、相同已解析配置与初始化合同的完整 online/optimizer/RNG/EMA 状态，不是 warm start。

所有臂保存规范要求的全部 EMA 与 online：P 为 fixed .990/.994/.996/.998/.999、ramp .998/.999；E 为 fixed .990/.992/.994/.996/.998、ramp .998。ramp 使用 `min(beta_target, max(0, 1 - 2 / step))`。EMA 是同一训练轨迹的不同权重，不能计为独立训练次数。

JSON 中一级评价规定：P 的 `fixed_996/ramp_998` 各测 s=.60/1.00/1.50；E 的 `fixed_994/fixed_996` 各测 λ=.50/.75/1.00。每个点完整 test750，分别报告 Cross600 和真实无 bypass 的 Same150，统一 S10。训练完成但评价未完成必须标 `TRAINED`，不能标作全部 DONE。二级全 EMA 展开、密化前沿、组合与独立留出评测按 R5.1 计划另行完成，不能从一级三点推定已经完成。
