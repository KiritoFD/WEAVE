# 消融影响与删减结论（2026-12-08）

**结论：** 当前闭集系统的目标画派识别主要靠正确的 E+A3 草稿和 GAN 驱动的 E 重绘；仅靠 P 目标标签无法补救 s=1 的错草稿。当前 1B CFG 是明确失败的生产简化候选：等内容三个锚点均掉分，且实现没有减少 P 调用。K1 类均值在已验收的三个等内容锚点均胜 production K8，说明现有 K8 场景检索并非闭集五画派最优默认；这还不是任意参考或 Holdout 的删除证据。

主指标为 Cross600 的 CSD Top-1；内容用 DINO-C，越高表示保留越多。所有差值均按本行所列参照计算，不能跨实验族相加。[等内容散点图](figures/impact_matched_content.png)只画 A4 固定权重、等内容的 24 个实测曲线估计及 150 源图簇、2000 次配对 bootstrap 95% 区间；三个横轴锚点均位于共同覆盖内，没有外推。[训练效应散点图](figures/impact_b1_training.png)展示新 batch32 的 seed42/43、online 权重，横轴是相对 full 的内容变化，纵轴是目标分类变化。两图源和数据分别为 [绘图脚本](plot_impact.py)、[A4 原始统计](data/A4_summary.json)及 [seed42](data/trained/b1_seed42_batch32/factorial.json) / [seed43](data/trained/b1_seed43_batch32/factorial.json) B1 统计。

**点级原始指标：** [单份 CSV](data/ablation_point_metrics_20261208.csv)，**357 个已验收工作点、每点一行**，149,929 字节，SHA-256 `24c099cae7a1b9f6d5f9a49268f1a04787b6ca27c1aa967e773c974a488ef248`。覆盖 A1–A5/基线 177 点、旧 batch96 B1/B2 70 点、新 batch32 seed42 B1/B2 70 点和 seed43 B1 40 点；`family+arm` 唯一标识工作点，训练点另列 batch/seed/online 或 EMA 与 checkpoint SHA。Cross600 和 Same150 各直接抄录已验收 `verified.json` 中的 Top-1、Margin、DINO-C/S、CLIP-S、Affinity、LPIPS 原值，Top-1 以 0–1 比例存储；`cross_n=600`、`same_n=150`，没有把 750 个任务摊成行，也没有重新聚合。`eval_sha256` 回指逐任务原件；[导出脚本](export_point_csv.py)可复算。

原始 JSON 归档：[旧 batch96 B1](data/trained/b1_seed42_batch96/evidence.tar.gz)（SHA-256 `a3ddf37f7631007cf6a87e8be8c3d60c4817d81e05e2a3b83067cd6cfd5741eb`）、[旧 batch96 B2](data/trained/b2_seed42_batch96/evidence.tar.gz)（`25617e4e78c9246e68ca536b655f86818b19f226e7f882ae1d9b5a99af2a557c`）、[新 batch32 seed43 B1](data/trained/b1_seed43_batch32/evidence.tar.gz)（`752cf4fdbe719e882190ec358994cab88945e6f2b2674fa09921762e89ed1978`）。新 batch32 seed42 的两包见[指标页](metrics_small_batch_e_seed42.md)。绘图已将这批 seed43 B1 纳入[357 点 Pareto](figures/ablation_verified.html)，每个 batch、训练 seed、权重类型独立分组。

| 影响（相对参照） | 协议与效应：ΔTop-1 pp [95% CI] | 内容/解释 | 处理 |
|---|---|---|---|
| 错 E+A3 草稿；错 P 目标条件 | A5 固定权重，P s=1：−63.33 [−67.67,−59.33]；−16.83 [−19.67,−14.00] | 两次错标签干预有交互，不能相加；s=1.5 时错 P 反而更大。 | 两路条件都保留。 |
| 完整 A3 校准 vs 不校准 | A1 raw 起点 +28.50 [24.33,32.67]；E 起点 +2.00 [−.17,4.33] | 起点依赖明显，E 起点区间跨零；raw 起点内容随之变化。 | 保留 raw 路径所需 A3；不把 E 起点的小效应写成普遍增益。 |
| 关闭 E 的 GAN，SWD 保留 | B1 新 batch32、online E λ=.90：seed42 −21.67 [−25.00,−18.50]，seed43 −15.33 [−18.50,−12.33]；下游 P s=1：−7.00 [−9.33,−4.67] / −6.00 [−8.50,−3.67] | 两训练 seed 方向一致，但 DINO-C 提高、LPIPS 降低；旧 batch96 P online −6.67 [−9.00,−4.50]。 | 保留 GAN；noGAN 是内容取舍，不是纯负面。 |
| 屏蔽 P 条件的 CNX384 | A2 固定权重、P s=1：−10.17 [−13.00,−7.33] | 只证明当前固定 P 依赖此输入，不证明训练容量必要。 | 保留当前 P 的 CNX 输入。 |
| 仅保留 CNX 判别器，移除 VGG 判别器 | B2 旧 batch96、seed42、online P s=1：−6.33 [−8.50,−4.17]；E λ=1：−8.67 [−11.50,−6.17] | 内容和 LPIPS 有改善；新 batch32 B2 已验收，但 step0 配对审计未完成。 | 保留 VGG 判别器；CNX-only 仅留实验记录。 |
| 1B 代替 4B CFG | A4 等 DINO-C=.50/.55/.61：−8.67 [−11.51,−6.37] / −5.05 [−7.72,−2.70] / −3.22 [−5.18,−1.27] | 当前实现仍做相同 P 调用，未测得推理加速；DINO-S/LPIPS 并非各锚点都更差。 | 可从生产候选入口去掉 1B；保留冻结实验代码与证据。 |
| K1 类均值代替 production K8 | A4 等 DINO-C=.50/.55/.61：+2.46 [+1.20,+3.70] / +3.20 [+1.68,+4.64] / +2.42 [+1.28,+3.61] | 当前五画派、固定 P 的分类与部分风格读数更好；任意参考和 Holdout 未验。 | K8 尚不能删除，K1 值得后续独立验证。 |

**删减结论。** 当前没有证据证明任何活跃生产模块在风格、内容、LPIPS、运行成本、多训练 seed 和独立 Holdout 上全面为负。可直接收束的是 **1B 简化 CFG 的生产候选地位**（等内容分类三锚点均败且当前无实际 NFE 节省）及 **CNX-only 判别器配方的推荐地位**；二者的历史实验实现、权重和原始评分继续保留。2B/3B、SWD、LCN、Q32、Y16、A3、K8 各有依赖、权衡或未完成的训练对照，不能按单一工作点删代码。此表不把 3060 的暂时连接失败当成队列停止，也不把尚未完成的 seed43/44、P/C 和 Holdout 写成结论。

其余原始统计：[A1](data/A1_summary.json)、[A2](data/A2_summary.json)、[A5](data/A5_summary.json)、[B1 batch32 factorial](data/trained/b1_seed42_batch32/factorial.json)、[B2 旧 batch96 配对](data/trained/b2_seed42_batch96/paired.json)。B1/B2 新 batch32 各工作点的七指标见[完整表](metrics_small_batch_e_seed42.md)；这些固定任务 bootstrap 区间不包括训练 seed 不确定性，且未校正多重比较。

![等内容目标分类效应散点图](figures/impact_matched_content.png)

![双 seed 的 E 训练损失消融散点图](figures/impact_b1_training.png)
