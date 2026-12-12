# ICME 2027 论文采纳 Checkpoint 与训练配方说明

- **更新日期**：2026-12-11
- **适用范围**：`icme2027/paper.tex`、`icme2027/paper_zh.tex`、`icme2027/figures/fig1_cleave_pareto.{pdf,png,svg}` 中独立 **E-Core（$\lambda \ge 0.50$）** 的主表与 Pareto 曲线。
- **说明**：`E -> A3 -> P` 联合分支仍沿用 [comparison.json](file:///g:/WEAVE/docs/performance/protocol_comparison/comparison.json) 中冻结的生产基线数据。

---

## 1. 采纳的 Checkpoint 资产

- **实验臂**：`E00_pixel4_frozen`（Seed 42，2800 updates）
- **采纳权重文件（Posthoc Snapshot EMA, $\beta = 0.994$）**：
  - 4090 节点路径：`/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code/runs/tuning_24h_seed42/E00_pixel4_frozen/e/ecore/E00_pixel4_frozen/derived/snapshot_ema_b994.pt`
  - SHA256：`08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35`
- **对应终点 Online 权重（用于轨迹重建与架构元数据）**：
  - 4090 节点路径：`/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code/runs/tuning_24h_seed42/E00_pixel4_frozen/e/ecore/E00_pixel4_frozen/online.pt`
  - SHA256：`6f5cfef822dfbd2a9083de56e53cfbdff4af4cb280d4947c5c39ac80592d3a75`
- **轨迹来源**：从 `online/` 目录（`trajectory_interval=100`，共 29 个步数快照 `0..2800`）经 `src.train.trajectory.posthoc.reconstruct(..., beta=0.994, step=2800)` 重建。

---

## 2. 训练配方（`E00_pixel4_frozen.json`）

- **训练入口**：`train.py --config configs/training/E00_pixel4_frozen.json`（位于 `/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code`）
- **初始化与随机流**：
  - `seed = 42`，`scratch = true`，`paired_rng = true`
  - `shared_init_dir = runs/tuning_24h_seed42/init/E_seed42`
- **核心训练超参**：
  - `updates = 2800`
  - `lr = 4.5e-4`（生成器），`discriminator_lr = 2.0e-4`（双判别器：VGG + ConvNeXt）
  - `batch_size = 32`，`micro = 32`，`pixel_micro = 4`
  - `online_only = true`，`trajectory_interval = 100`，`posthoc_beta = 0.994`
- **依赖资产**：
  - `s10`: `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt`
  - `pool_c`: `runs/v28_unified/pools/pool_C.pt`
  - `convnext`: `convnext_tiny-983f1562.pth`
  - `vgg16`: `vgg16-397923af.pth`

---

## 3. 同步更新的主表与 Fig. 1 实测数值（WikiArt All750，S10 解码）

| 档位 | CSD Top-1 $\uparrow$ | DINO-S $\uparrow$ | DINO-C $\uparrow$ | CLIP-S $\uparrow$ | LPIPS $\downarrow$ | BSS $\uparrow$ | 对比原 `HELIOS E` 的 BSS 变化 |
|---|---|---|---|---|---|---|---|
| **$\lambda = 0.30$**（补测） | 23.87% | 0.4366 | 0.9160 | 0.6922 | 0.2248 | 0.1520 | 延伸至极高内容区间 |
| **$\lambda = 0.40$**（补测） | 33.87% | 0.4483 | 0.8784 | 0.7016 | 0.2970 | 0.2379 | 完整覆盖 High-Content 末端（DINO-C +0.0038） |
| **$\lambda = 0.50$** | 45.73% | 0.4618 | 0.8386 | 0.7100 | **0.3510** | 0.3279 | **+0.0075**（原 0.3204） |
| **$\lambda = 0.75$** | 57.20% | 0.4965 | 0.7706 | 0.7260 | 0.3961 | 0.4591 | **+0.0044**（原 0.4547） |
| **$\lambda = 0.90$** | 62.93% | 0.5084 | 0.7322 | 0.7309 | 0.4213 | 0.5063 | -0.0152（原 0.5215；DINO-C +0.0243） |
| **$\lambda = 1.00$**（仅 Fig.1） | 75.20% | 0.5360 | 0.6052 | 0.7411 | 0.5535 | 0.5820 | **+0.0139**（原 0.5681；全指标严格支配） |
