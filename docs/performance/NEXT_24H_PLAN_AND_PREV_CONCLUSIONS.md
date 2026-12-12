# WEAVE 4090 上轮结论总结与新一轮 24h 串行队列方案

- **日期**：2026-12-11
- **执行节点**：RTX 4090 24GB（`/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210`）
- **tmux 会话**：`weave_24h_next`（执行脚本 `runs/queue/next_24h_serial.sh`）

---

## 1. 上一轮（12-10 ~ 12-11）实验结论：哪些配方好、为什么

基于 `Cross600` + `Same150` 换算的 **All750** 实测账本（[ALL750_PHASE_A_LEDGER.md](file:///root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/ALL750_PHASE_A_LEDGER.md)）：

1. **P-Core 最强与帕累托前沿发现**：
   - **`P00_b64_frozen`（`batch=64, lr=3e-4, pool_c=15%`）**：`posthoc_ema` 在 `s=1.00` 达到 **`All750 Top-1 = 77.1%`、`BSS = 0.642`**（刷新原论文现役纪录 `0.6396`）；在 `C=0.6304`（StyleGallery 锚点）插值达到 **`71.45%`**（高于原 `70.55%` **+0.90 pp**）。但代价是相对 `b128` 内容分略降（`s=1.00` `DINO-C=0.568` vs `P01` `0.593`），原因在于 `batch` 减半而 `lr` 未按 $\sqrt{2}$ 缩放。
   - **`P05_pool25_frozen`（`Pool C=25%`）**：与 `P01_b128` 内容保留同档（`s=1.00` `DINO-C=0.589`, `BSS=0.635`），且在困难流派 **`Ukiyo-e`** 上取得全场最高 **`77.5%`**（`@s=1.25`，Cross600）。
   - **`P06_y16half_frozen`（`y16_coefficient=0.05`）**：证明适度降低 $Y_{16}$ 权重能有效保护高风格强度下的内容分（`s=1.25` `DINO-C=0.504` 全场最高）。
   - **明确退步**：`P02_lrhalf`（`lr=1.5e-4 @ b128`）严重欠拟合，`Top-1` 跌至 `68.5%`、`Ukiyo-e` 跌至 `19.2%–28.3%`。

2. **E-Core 最强与帕累托前沿发现**：
   - **`E00_pixel4_frozen`**：已正式替换 ICME 论文 Fig. 1 与 Table 1 独立 E-Core（`l=1.00` All750 `Top-1=75.20%, BSS=0.5820`，全指标严格支配原基线；`l=0.50` 保持全表最佳 `LPIPS`）。
   - **`E06_adv075_frozen`（`adversarial_weight=0.075`）**：1-NFE 单步在 `l=1.00` 将 `All750 Top-1` 推高至 **`79.3%`**、`BSS=0.600–0.601`，`Ukiyo-e` 升至 `48.3%`（Cross600）。
   - **`E01_pixel8_attempt4`** 与 **`E04_gd_lr_low_frozen`**：`pixel_micro=8` 显著提升 `DINO-S` 与 `BSS`；`E04` 通过双降 G/D 学习率将 `Ukiyo-e` 单独拉高至 **`46.7%`**（比 `E01` 的 `35.8%` 高 `+10.9 pp`）。

3. **EMA 衰减率 $\beta$ 结论**：
   - P 核心对 $\beta \in [0.994, 0.998]$ 几乎不敏感；E 核心 $\beta=0.998$ 过长平滑会损伤风格与 `Ukiyo-e`（`-10.8 pp`），推荐 **`0.990–0.994`**。

---

## 2. 已修复的 3 个代码拦截

1. **`src/eval/ablation/trained/contracts.py:113`**：放宽为 `0 < item.step <= training_steps`，解锁中间训练轨迹点（`step=2000, 2500, 3000`）评测。
2. **`src/train/core/e_core.py:738-755`**：当 `include_cnx_discriminator=false` 时支持从共享双判别器 `step0` 过滤加载 VGG 判别器参数子集，解锁 `E05_vggonly_fixed`。
3. **`--families A2,A4`**：修正 `src.eval.ablation.runner` 参数传参，去除自动包含的 `baseline`。

---

## 3. 新一轮 24h 串行队列排程（`weave_24h_next`）

- **阶段 1：零训练推理挖矿（~3.5h）**
  - **1A**：对 `P00_b64_frozen`、`P05_pool25_frozen`、`E01_pixel8_attempt4`、`E06_adv075_frozen` 评测 `step=2000/2500/3000(2800)` 早停轨迹点。
  - **1B**：用新建 `src/infra/experiments/eval_joint_pair.py` 交叉评测 $3\times 3$ 新 E × 新 P 组合：`{E00, E01, E06} × {P00, P01, P05}` @ `s ∈ {0.85, 1.00, 1.25}`（27 工作点）。
  - **1C**：补跑 `src.eval.ablation.runner --families A2,A4`。
- **阶段 2：6 个高胜率新训练臂 + 全曲线评测（~13.5h）**
  - **P-Core**：`P07_b64_pool25`、`P08_b64_lr2e4_pool25`（$\sqrt{2}$ 缩放 `lr=2.1e-4`）、`P09_b64_pool25_y16_075`（`y16_coefficient=0.075`）。
  - **E-Core**：`E08_pixel8_adv060`、`E09_pixel8_adv065_gdlrlow`（`pixel8 + adv=0.065 + g/d_lr_low`）、`E05_vggonly_fixed`。
- **阶段 3：自动选优与细粒度 $\tau_0(s)$ 扫描（~1.5h）**
  - `src.infra.experiments.select_and_finalize` 自动选出 All750 BSS 最优的 `(E*, P*)` 组合，执行 `s ∈ {0.80, 0.85, 0.90, 0.95, 1.00, 1.05}` 细粒度扫描并输出 `FINAL_24H_NEXT_REPORT.md`。
