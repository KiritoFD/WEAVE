# ICME 2027 论文最终采纳 Checkpoint 与训练配方说明

- **更新日期**：2026-12-13
- **适用范围**：`icme2027/paper.tex`、`icme2027/paper_zh.tex`、`icme2027/figures/fig1_cleave_pareto.{pdf,png,svg}` 与 `docs/performance/data/paper_frontier_final.json`。

---

## 1. 采纳的 Checkpoint 资产

| 组件 | 实验臂 | 权重 / SHA-256 | 说明 |
|---|---|---|---|
| **E-Core** (11.13M, 1-NFE) | `E00_pixel4_frozen` (2800 updates, EMA $\beta=.994$) | `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35` | 高内容/快中段 ($\lambda\le 0.90$) 及 P-Core 草稿 |
| **P-Core 均衡主推** (44.54M) | `P11_dc65_k8` (3500 updates, EMA $\beta=.996$, `drop_content=0.65`) | `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0` | 配合 `K1` 均值 + `2B` + $I_{09}$ ($\tau_0=.67, \lambda=.90, w_{\mathrm{mul}}=1.20$) |
| **P-Core 深重绘** (44.54M) | `P00_b64_frozen` (3500 updates, EMA $\beta=.996$, `drop_content=0.30`) | `cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16` | 保留 `K1+4B` ($s=1.35$) 覆盖深度重绘极值端 |
| **A0 Encoder / S10B Decoder** | 冻结编码器 / 剪枝解码器 (10.66M) | `70715532...` / `ac0bf250...` | 统一编码与 S10B 解码协议 |
| **Offline Movement Bank** | `k8_cnx417_bank.pt` | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` | 训练 75% 实例 + 25% K8 原型；推理取 `K1` 均值 |

---

## 2. 最终主表与 Fig. 1 实测数值（WikiArt All750，S10B 解码）

| 工作点 | CSD Top-1 $\uparrow$ | DINO-S $\uparrow$ | DINO-C $\uparrow$ | CLIP-S $\uparrow$ | LPIPS $\downarrow$ | BSS $\uparrow$ | RTX 3060 (B4) |
|---|---|---|---|---|---|---|---|
| **E-Core ($\lambda=.50$)** | 45.73% | 0.4618 | 0.8386 | 0.7100 | **0.3510** | 0.3279 | **160.4 ms** |
| **E-Core ($\lambda=.75$)** | 57.20% | 0.4965 | 0.7706 | 0.7260 | 0.3961 | 0.4591 | **160.4 ms** |
| **E-Core ($\lambda=.90$)** | 62.93% | 0.5084 | 0.7322 | 0.7309 | 0.4213 | 0.5063 | **160.4 ms** |
| **E$\to$P (`P11+I09`, K1+2B, $s=.90$)** | 84.00% | 0.5896 | 0.5739 | 0.7621 | 0.5542 | **0.6734** | 253.3 ms* |
| **E$\to$P (`P11+I09`, K1+2B, $s=1.25$)** | 92.40% | **0.6245** | 0.4045 | 0.7859 | 0.6544 | 0.5897 | 253.3 ms* |

*\*注：`P11` 与 `P00` 共享完全相同的 44.54M P-Core 结构与 14 次评估 2B 计算图，RTX 3060 端到端延迟沿用同图实测（B4 `253.3 ms` / B1 `290.5 ms`）。对齐 StyleGallery 内容锚点 `C=0.6304` 时，`P11+I09 K1+2B` 达 **79.63%** Top-1（**+18.43 pp**）、`0.5677` DINO-S、`0.6595` BSS；`Holdout-750` ($s=.90$) 达 **85.47%** Top-1、**0.6791** BSS。*
