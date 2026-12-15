# HELIOS-VAE 实验文档

本页记录 HELIOS 潜空间 VAE 的独立实验线，不改 E-Core / P-Core / A3 的网络结构、条件合同或推理调度。当前 V2 已完成 step 7000 训练并导出推理权重；V3 已实现双正则训练入口与配置。

## 1. 实验臂

| 实验 | 训练目标 | 状态 |
|---|---|---|
| V0 | 原始 A0 Encoder + S10B Decoder | 冻结基线 |
| V1 | 仅重建微调对照 | 未启动 |
| V2 | 重建 + latent Style CE | 已完成 step 7000，结果见 [RESULTS.md](RESULTS.md) |
| V2R | 修正版：统计头预训练 + Encoder 梯度校准/重校准 + 全联合训练 + 尺度恢复，下游恢复采纳 batch 与 pixel_micro=4 | 已完成训练与下游评测，结果见 [RESULTS.md](RESULTS.md) 第 3 节 |
| V3 | 重建 + latent Style CE + Content Q32 cosine | 已完成训练（best step 8000）与下游 P/E 评测；Pareto 未外移，见 [RESULTS.md](RESULTS.md) 第 2 节 |

所有实验共享同一份 WikiArt RGB 数据、同一切分与顺序、同一套 A0/S10B 初始化和下游固定 E/P 配方。最终判断以下游 E/P 重训后的 All750/Holdout 质量前沿为准，不只看 VAE 分类准确率。

## 2. 数据

- 原始图像：完整 WikiArt 官方 RGB jpg，在线解码为 512×512 BICUBIC，`[-1,1]` 归一化。
- 清单与切分：沿用 S10B 的 `wikiart_512_raw_manifest.json` 与 `raw_index_train.npy` / `raw_index_holdout.npy`。
- 规模：train 78,661，holdout 2,048，全部 136 个 WikiArt 风格标签。
- 不使用 Test750 或独立 Holdout 图像参与 VAE 训练；不引入额外增强。
- 数据读取实现：[wikiart_data.py](../../../tools/art_vae/wikiart_data.py)。

## 3. 模型与损失

主体结构不变：A0 Encoder + quant_conv，S10B Decoder + post_quant_conv（PQC 保留在 S10B 内）。潜空间按仓库约定取 `z = 0.18215 * mu`。

### 3.1 重建损失

```text
L_rec = L1(x, x_hat) + 0.5 * LPIPS@512(x, x_hat) + 1e-4 * KL_elem
```

KL 保持逐元素平均口径，不替换为求和口径。

### 3.2 V2：Style CE

Style Head 为 4×64×64 → 3×3 Conv/GN/SiLU → stride-2 Conv/GN/SiLU → stride-2 Conv → Mean+Std+Max 池化（384）→ LayerNorm/Linear/SiLU/Linear(136)。对 `z` 不 detach，梯度回传到 Encoder。

```text
L_V2 = L_rec + lambda_s * CE(H_s(z), y_style)
```

### 3.3 V3：Style + Content 双正则

Content Head 为两层 stride-2 卷积：4×64×64 → 32×32×32 → 32×16×16。内容目标 Q32(x) 由冻结的灰度 ConvNeXt-Tiny Stage-3 特征与固定 Stiefel 基（384×32）离线计算，按原始图像顺序缓存为 float16 `(N,32,16,16)`。训练时只读缓存，不更新 ConvNeXt 或 Stiefel 基。

```text
L_con = mean_{b,i} (1 - cos(H_c(z)_{b,i}, Q32(x)_{b,i}))
L_V3  = L_rec + lambda_s * CE(H_s(z), y_style) + lambda_c * L_con
```

- 实现：[heads.py](../../../tools/art_vae/heads.py)、[losses.py](../../../tools/art_vae/losses.py)、[train_ce.py](../../../tools/art_vae/train_ce.py)。
- Q32 缓存构建：[build_q32_cache.py](../../../tools/art_vae/build_q32_cache.py)。
- V3 配置：[v3_dual_ce.json](../../../configs/vae_helios/v3_dual_ce.json)。

### 3.4 正则权重校准

在每个实验开始前，用固定 seed 4242 抽取 5 个 calibration batch（每批 4 张），在 `mu` 上分别测量：

```text
||grad_mu L_rec|| / ||grad_mu L_sty||
||grad_mu L_rec|| / ||grad_mu L_con||
```

取中位数后按目标梯度比例得到 `lambda_s` 和 `lambda_c`，并冻结整个训练过程：

- Style 目标比例：重建 latent 梯度的 20%。
- Content 目标比例：重建 latent 梯度的 10%。
- 权重裁剪范围：`[1e-4, 10.0]`。

V2 实测校准：`median_ratio = 0.073003`，`lambda_s = 0.014601`（未触发裁剪）。

## 4. 训练配方

| 项目 | 设置 |
|---|---|
| 初始化 | A0 Encoder + S10B Decoder |
| 分辨率 / 精度 | 512×512 / BF16 autocast |
| Effective batch | 16 |
| Microbatch | Stage A 8；Stage B 6 |
| 总更新 | 8,192（约 1.67 个 WikiArt epoch） |
| Stage A | 0–500：Encoder 尾部 + quant_conv + 辅助 Head，S10B 全冻结 |
| Stage B | 500–8192：完整 Encoder + S10B `mid_block` / `up_blocks[0]` + 辅助 Head；PQC 与高分辨率解码层冻结 |
| 优化器 | fused AdamW，betas `(0.9, 0.99)`，weight decay `1e-4` |
| 学习率 | Encoder `1e-5`，Decoder `5e-6`，Head `3e-4` |
| 调度 | warmup 150，cosine floor 0.1，grad clip 1.0 |
| 编译 | encoder + decoder `torch.compile(dynamic=False)`，复用 inductor cache |
| seed | 42 |

V2/V3 使用同一份 `training` 超参；V3 只额外打开 `content` 段并读取 Q32 缓存。

## 5. 运行与检查

```bash
python -m tools.art_vae.train_ce --config configs/vae_helios/v2_style_ce.json --check
python -m tools.art_vae.train_ce --config configs/vae_helios/v2_style_ce.json
python -m tools.art_vae.train_ce --config configs/vae_helios/v3_dual_ce.json --check
python -m tools.art_vae.train_ce --config configs/vae_helios/v3_dual_ce.json
```

V3 首次运行前需要先构建 Q32 缓存：

```bash
python -m tools.art_vae.build_q32_cache \
  --out-dir runs/vae_helios/v3_dual_ce/data
```

缓存输出为 `q32_train.npy`、`q32_holdout.npy` 和 `q32_cache_manifest.json`（记录 shape、dtype、来源、W 基哈希与缓存哈希）。

## 6. Checkpoint 与导出

- 每 `save_interval = 250` 更新保存一次 `last.pt`（含 optimizer/scheduler/RNG，用于精确续训）。
- 同一时刻导出无 optimizer 的可推理快照到 `inference/`：
  - `stepXXXXX_s10b_decoder.pt`
  - `stepXXXXX_vae_encoder.pt`
  - `stepXXXXX_style_head.pt`
  - V3 额外：`stepXXXXX_content_head.pt`
  - `stepXXXXX_meta.json`（step、variant、lambda、文件大小）
- 训练结束额外写出根目录最终导出 `s10b_decoder.pt`、`vae_encoder.pt`、`style_head.pt`、V3 `content_head.pt` 与 `export.json`（SHA256、字节数、校准和最佳验证）。
- 中间快照只保留推理权重，不保留 optimizer；`last.pt` 是唯一完整续训状态。

## 7. 下游资产迁移

V2 step 7000 的迁移由 [vae_migrate.py](../../../src/adapt/vae_migrate.py) 完成，重建 V18 train/holdout latent、C64/Y64、luma projection、Test750 source latent、固定 Stiefel 基 Q32、K8 bank、E raw stats、A3 priors、E 教师池和 P Pool C。迁移结果与哈希见 [RESULTS.md](RESULTS.md) 及下游训练配置 [p_core_v2_7k.json](../../../configs/vae_helios/p_core_v2_7k.json)、[e_core_v2_7k.json](../../../configs/vae_helios/e_core_v2_7k.json)。每个 latent 空间的资产必须与其 VAE SHA 绑定，不能跨空间混用。

下游 E/P 在迁移资产上的重训结果与 `pixel_micro` 的影响见 [E_PIXEL_MICRO.md](E_PIXEL_MICRO.md)。
