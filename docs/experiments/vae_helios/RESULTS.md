# HELIOS-VAE 实验结果

## 1. V2 Style CE

### 1.1 训练概况

- 配置：[v2_style_ce.json](../../../configs/vae_helios/v2_style_ce.json)
- 数据：完整 WikiArt RGB，train 78,661 / holdout 2,048，136 风格。
- 运行：seed 42，effective batch 16，计划 8,192 updates；在 step 7000 停止并导出 step 7000 推理权重。
- 校准：`median_ratio = 0.073003`，目标比例 0.2，`lambda_s = 0.014601`。
- 停止原因：需要将 step 7000 权重用于下游资产迁移与 E/P 重训。由于当时 `last.pt` 覆盖写入，step 5000 等更早完整状态未单独保留；随后训练入口已改为每 250 步导出无 optimizer 推理快照（见 [README.md](README.md) 第 6 节）。

### 1.2 验证指标（256 holdout）

完整逐行数据见 [metrics.csv](metrics.csv)。

| step | stage | recon L1 | recon LPIPS | PSNR | 136-way style acc | z_std | z_rms |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 500 | A | 0.068486 | 0.085489 | 24.5046 | 0.1914 | 0.8098 | 0.8117 |
| 1000 | B | 0.067309 | 0.079694 | 24.6575 | 0.1836 | 0.7893 | 0.7911 |
| 1500 | B | 0.066834 | 0.078380 | 24.7241 | 0.1836 | 0.7729 | 0.7746 |
| 2000 | B | 0.066778 | 0.077073 | 24.7313 | 0.2070 | 0.7596 | 0.7613 |
| 2500 | B | 0.066592 | 0.076467 | 24.7566 | 0.2188 | 0.7487 | 0.7504 |
| 3000 | B | 0.066588 | 0.075833 | 24.7527 | 0.2227 | 0.7415 | 0.7431 |
| 3500 | B | 0.066746 | 0.074863 | 24.7546 | 0.2266 | 0.7308 | 0.7324 |
| 4000 | B | 0.066327 | 0.074882 | 24.7956 | 0.2500 | 0.7252 | 0.7267 |
| 4500 | B | 0.066438 | 0.074320 | 24.7790 | 0.2578 | 0.7208 | 0.7223 |
| 5000 | B | 0.066281 | 0.074232 | 24.7985 | 0.2891 | 0.7170 | 0.7185 |
| 5500 | B | 0.066303 | 0.073894 | 24.7977 | 0.2578 | 0.7159 | 0.7174 |
| 6000 | B | 0.066308 | 0.073763 | 24.7984 | 0.2656 | 0.7120 | 0.7135 |
| 6500 | B | 0.066263 | 0.073651 | 24.8045 | 0.2734 | 0.7095 | 0.7110 |
| 7000 | B | 0.066258 | 0.073549 | 24.8076 | 0.2500 | 0.7087 | 0.7102 |

### 1.3 判读

- 重建相对原 S10B holdout 记录（L1 `0.06865`、LPIPS `0.08514`）持续改善：step 7000 L1 `0.066258`、LPIPS `0.073549`、PSNR `24.8076`。
- 136 类风格验证准确率在 0.18–0.29 区间波动，256 张 holdout 下单次波动较大；该指标只作 VAE 层健康监控，不作为最终冠军依据。
- Latent `z_mean` 接近 0，`z_std` 从 0.8098 缓降到 0.7087（约 -12.5%），四通道 std 在 step 7000 为 `[0.7371, 0.8296, 0.5955, 0.5898]`，未出现坍塌。
- 下游 E/P 训练使用固定的原论文配方，不因新 latent 尺度重调 CFG 或 loss。

### 1.4 step 7000 导出权重

本地导出目录：`runs/vae_helios/v2_style_ce_7k/exports/`。

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| `step7000_s10b_decoder.pt` | 42,678,664 | `665c7ad1f5afdba68d1caa762f2912b8e26fee6f21538480f56420218d3c3aee` |
| `step7000_vae_encoder.pt` | 136,692,150 | `6d94f529cb7a942faf10c2c56521536f591820dcf43cff744f5076542ecaefd1` |
| `step7000_style_head.pt` | 650,962 | `cc09f3ccacbebfcb898112fb69dcbcfb4d662a632d37e2fa56685ed7c510e8e1` |

本地 SHA256 已与导出记录逐一核对一致。

### 1.5 V2-7k 下游资产迁移

使用 [vae_migrate.py](../../../src/adapt/vae_migrate.py) 在新 latent 空间重建：

- V18 train/holdout latent、C64/Y64、luma 投影。
- Test750 source latent、C64、Q32、cnx_gray。
- 固定 Stiefel 基 `W_stiefel_cnx` 保留原值，Q32 重新提取。
- K8 bank 保留原 `core_idx_per_style` 样本 ID；旧逐样本簇标签缺失，子簇用固定种子在新特征上重建并记录差异。
- E raw stats、A3 priors。
- E-Core 教师池：7,500 行 `hiC/hiS` 经旧 S10B decode → 新 VAE encode；bridge 诊断重解码 L1 `0.012159`。
- P-Core Pool C：1,200 行 `z_real` 替换为 `new_train_z[real_idx]`，`real_idx/tid/y16` 保持原配对语义。

Latent 健康统计：

| split | mean | std | rms | 四通道 std |
|---|---:|---:|---:|---|
| train | 0.060159 | 0.760774 | 0.763148 | [0.8282, 0.8964, 0.6250, 0.6228] |
| holdout | 0.064148 | 0.753229 | 0.755955 | [0.8046, 0.8729, 0.6520, 0.6190] |

下游配置：[p_core_v2_7k.json](../../../configs/vae_helios/p_core_v2_7k.json)（P11，batch 224/micro 112，3,500 updates）、[e_core_v2_7k.json](../../../configs/vae_helios/e_core_v2_7k.json)（E00，2,800 updates）。

下游训练与评测的后续结果见 [E_PIXEL_MICRO.md](E_PIXEL_MICRO.md)：P 已在 3060 以保守 batch 完成重训，E 因显存改为 `pixel_micro=1` 后 E-only 与 E+P 曲线均明显低于论文点，`pixel_micro` 对像素监督样本数与对抗信号的影响被确认为主要嫌疑因素，px=4 对照待补。

## 2. V3 Dual CE

V3 训练入口、Content Head、Q32 缓存构建脚本和 [v3_dual_ce.json](../../../configs/vae_helios/v3_dual_ce.json) 已就绪；V3 结果将在训练与下游评测完成后补记。V3 每个 250-step checkpoint 均保存 `s10b_decoder`、`vae_encoder`、`style_head`、`content_head` 的推理快照，避免再次丢失中间权重。
