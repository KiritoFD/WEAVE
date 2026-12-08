# 主模型（闭集 5 风格）从零训练流程 — 逐文件核对

> 目的：把 CLEAVE 主模型的**从头训练**链路摸清，用于在 P2A-256 / R5-WikiArt 上原样复刻。
> 核对日期 2026-12-08。以下每条都对应仓库里的实际代码位置。

## 0. 一句话链路

```
数据集 → A0 编码潜变量 → v18 缓存(c64/y64/dino16/style_bank/luma_proj)
      → V32 CNX 资产(W_stiefel, Q32, K8-417 bank, E stats)
      → P-Core 从零训 3500 步（自配对 + 15% Pool C 真跨风格对）
      → 教师池（两档 hiC/hiS 草稿，7500 对）
      → E-Core 从零训 2800 步（蒸馏教师草稿）
      → 评测
```

## 1. v18 缓存（潜变量与结构特征）

- 构建：`exp/v18/style_bank.py::build_or_load_ccf_cache`，落盘 `runs/v18/cache/ccf_pool_cache.pt`。
- 输入：`pool_dir` 下每风格一个分片 `<sid>_<style>.pt`，字段 `{ids, z}`；`clean_balanced_pool`（`exp/v18/__init__.py:73`）按 `train_per_style=880 / hold_per_style=60` 做 1:1:1:1:1 平衡，并**剔除 Test750 与 references**。
- 产出字段：`train/holdout` 各自的 `z, sid, ids, c_64, y_64, dino_16`，外加 `style_bank`（`build_submode_bank`）与 `luma_proj`（`fit_latent_luma_proj`）。
- `c_64 = rgb_to_structure_64(S10 解码 RGB)`、`y_64 = avg_pool8(gray)`、`dino_16 = extract_whitened_dino_layout`。
- 另有 `test750_struct_cache.pt`（750 任务源的 c64/dino16），WikiArt 专用。

## 2. V32 CNX 资产（Q32 与 417 风格向量）

- 构建：`exp/v32_nodino/build_cnx_assets.py::build_or_load_cnx_assets`，落盘 `runs/v32_nodino/cache/`：
  - `cnx_stiefel_cache.pt`：在 train 灰度 token 上做 SVD 得 `W_stiefel_cnx (384×32)`，再算 train/holdout/test 的 `Q32`，并记录 Gram 泄漏审计。
  - `k8_cnx417_bank.pt`：`417 = Oklab27 + Haar6 + ConvNeXt-S3-RGB-mean384`，标准化后按 **`old_bank["core_idx_per_style"]`（来自 `runs/v20/cache/core_knn_bank.pt`）** 取每风格 180 张核心样本做 K=8 球面 k-means，存 `sub_raw417 / sub_scene / sub_exemplar_z / core_idx_per_style`。
  - `ecore_raw_stats_cnx417.pt`：每风格 64 张的 417 统计，供 E 条件化。
- **注意**：`core_idx_per_style` 依赖旧 v20 bank，新数据集必须自己重算 k-NN-30 核心索引。

## 3. P-Core 从零训练

- 入口：`python train.py --config configs/training/p_core_v35.json`（`scratch: true`）。
- 代码：`src/train/train.py::trainer_call` → `src/train/core/p_core.py::train_pcore_v35`。
- 数据：**硬编码** `runs/v18/cache/ccf_pool_cache.pt`（`p_core.py:330`），Pool C 走 `assets.pool_c: runs/v28_unified/pools/pool_C.pt`（config 可覆盖）。
- 采样：85% k-NN-30 自配对 + 15% Pool C 真跨作品对；batch 128 / micro 32，3500 步，LR 3e-4，EMA .996。

## 4. 教师池（E 的监督来源）

- 主流程：`exp/v28_unified/phase3_4_5.py::build_pool_v22_clean` → `runs/v28_unified/pools/pool_V22_clean.pt`。
- 内容：`{src, tid, same, hiC[7500,4,64,64], hiS[7500,4,64,64], recipe_hash}` —— 7,500 对，每对两档草稿。
- 教师：`V22CleanTeacher`（WikiArt 专用模型，Peak1500 两档 hiC/hiS）。
- **新数据集没有 V22 教师**，唯一可行替代是**用刚训好的新 P 两档自蒸馏**（山水链就是这么做的）。

## 5. E-Core 从零训练

- 入口：`python train.py --config configs/training/e_core_v35.json`（`scratch: true`）。
- 代码：`src/train/core/e_core.py::train_ecore_nodino`。
- 数据：`runs/v18/cache/ccf_pool_cache.pt`（硬编码，`e_core.py:623`）+ 教师池。
- 教师池路径**可由 config 覆盖**：`recipe["teacher_pool_path"]`（`e_core.py:684`）——这是唯一不需要改代码的注入点。
- 2800 步，batch 96 / micro 32 / pixel 4，LR 4.5e-4，EMA .994。

## 6. 在 P2A / R5 上复刻需要改什么

| 环节 | 现状 | 复刻方案 |
|---|---|---|
| v18 缓存 | 路径硬编码、WikiArt 分片格式 | 新写 `src/adapt/prepare.py`：数据集 → `<release>/runs/v18/cache/ccf_pool_cache.pt`，沿用 `rgb_to_structure_64 / extract_whitened_dino_layout / fit_latent_luma_proj / build_submode_bank` |
| CNX 资产 | 依赖旧 v20 `core_idx_per_style` | 同上模块内重算每风格 k-NN-30 核心索引，再跑 K8 球面 k-means，落三个 `.pt` |
| Pool C | `runs/v28_unified/pools/pool_C.pt` | 新数据集真实跨风格对，同格式落盘 |
| P 训练 | 路径硬编码 | 用**独立 release 目录**把新缓存放在同名相对路径，代码零改动 |
| 教师池 | V22 专用 | 用新 P 两档生成 7,500 对，`teacher_pool_path` 注入 |
| E 训练 | 路径硬编码 + pool 可配置 | 同 release，`teacher_pool_path` 指向新池 |

## 7. 为什么不用山水链

山水链（`src/shanshui_styles/`）是"照片→3 子风格"的**独立训练器**：自己的 prepare、自己的 P/E 训练循环、3-way CSD 评测，不复用主训练器的 v18/CNX 资产体系。它能跑，但产物与主模型不同源，无法声称"复刻主流程"。主流程的教师是 V22（强外部教师），山水链的教师是自己刚训的 P——这一点在新数据集上无法避免，但其余每一环（缓存字段、Q32、417 bank、Pool C、P/E 超参）都应与主流程一致。
