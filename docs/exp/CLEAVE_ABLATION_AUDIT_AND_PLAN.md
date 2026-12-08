# CLEAVE 消融证据审计与下一步实验计划

更新于2026-12-07。本文保存历史V35、3060的25臂与R6.1证据；当前完整执行计划以[消融计划](../ablation/plan.md)为准，状态以[进度](../ablation/progress.md)为准。新A1–A5的177臂队列已启动，B/C/三seed尚未运行；旧建议不限制当前已授权范围。

## 0. 结论先行

**最大已测系统收益来自 P-Core 的目标风格起点，E 草稿是其中主要来源。** 在 P1 的 `s=1.00`，固定 44M P、噪声和调度，Cross600 Top-1 从原图的 10.17% 升至 E 草稿的 66.17%（+56.00 pp），再加 A3 到 69.00%（+2.83 pp）。原图仅校准色度得到 17.17%。E 相对该对照为 +49.00 pp，95% CI [+45.50,+52.33]。固定正确 P 条件，正确草稿相对错目标草稿为 +65.33 pp。固定正确草稿，正确 P 条件相对错条件为 +16.00 pp。ICME 表原来互换了 A4/A5 的行名，现已按源码纠正。 [P1 源码](../../exp/v35_final/p0_p2_evals.py#L174) · [P1 与 P9 结果](../system/final/04_EVIDENCE_AND_TUNING.md)

**RTX 3060 的历史冻结权重对照复核了相同结论。** 在独立冻结部署V35管线的 `s=1.00`，原图换 E 草稿增加 **54.00 pp**。两侧都启用完整 A3 时，E 草稿仍增加 **27.83 pp** [24.50, 31.33]。在原图上加 A3 增加 28.83 pp，在E草稿上加A3增加2.67 pp；2026-12-06的150-source/2000次复算区间为[.50,4.84]，旧汇总采用[.33,5.00]，两次统计分别保留。两个因素的 Top-1 交互点估计为 −26.17 pp，旧汇总保存的是各臂相对完整路径的配对区间。 [3060 原始汇总](data/3060_v35_ablation_full.json)

| R3 B3，固定强度 | 44M：原图 → E+A3 的 Cross600 Top-1 | ΔTop-1，95% CI | ΔDINO-C / ΔDINO-S | 固定 E+A3：22M → 44M ΔTop-1 |
|---|---:|---:|---:|---:|
| s=.85 | 4.83% → 57.83% | +53.00 pp [+48.67,+57.33] | −.2020 / +.0874 | +1.17 pp |
| s=1.00 | 11.17% → 69.67% | +58.50 pp [+54.83,+62.00] | −.1920 / +.0809 | +2.67 pp |

B3 共八臂，每臂 750 项，区间基于 150 个源图簇的配对重采样。扩容在 `s=.85` 的 Top-1 区间跨零。固定起点的其他结果仍有价值，例如强重绘 `s=1.50` 的容量收益来自另一组对照。 [B3 实测表](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b3_measurements.md) · [B3 析因数据](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/b3_effects_existing.json)

| P8/P9c，等 DINO-C | 原图 | 原图+完整 A3 | E+A3 | E 在保留 A3 时的增益 [95% CI] | 完整起点比原图 [95% CI] |
|---:|---:|---:|---:|---:|---:|
| .50 | 42.64% | 67.21% | 76.48% | +9.26 pp [7.07, 11.62] | +33.84 pp [30.93, 36.86] |
| .61 | 27.06% | 51.35% | 62.68% | +11.33 pp [8.73, 13.88] | +35.62 pp [32.20, 38.76] |
| .70 | 16.17% | 36.70% | 53.57% | +16.86 pp [13.61, 19.78] | +37.39 pp [33.53, 40.87] |

从 4090 回收历史评分后，用 22 份同序 Test750 文件的全精度读数插值。对 150 个源图簇做 2,000 次配对重采样，每次重算各曲线的 DINO-C 与 Top-1，并核验所有重采样曲线均覆盖三个内容锚点。区间仅覆盖源图抽样。无 E 时，完整 A3 提供 +20.53～+24.57 pp，说明 A3 的边际收益依赖起点。固定 latent 的 S10B 在 `s=1.00` 提升 +12.17 pp，共同训练 seed 上 Stiefel 相对白化提升 +6.67 pp。 [等内容统计与逐文件 SHA-256](data/p9_anchor_equal_content.json) · [复算脚本](../../src/research_assets/audit_p9_anchor.py) · [历史评分包](../../runs/v35_final/recovered_4090_20261206/p1_p8_p9_eval.tar.gz) · [P4/P9b 归档](../system/final/04_EVIDENCE_AND_TUNING.md)

**训练损失中，R6.1 单 seed 的 GAN 主效应最大。** RTX 4090、seed 42、Patch-SWD 关闭的 E000–E111 八臂覆盖全部 Moments/GSS/GAN 组合（E101 续训至同预算）。在 `λ=.75`、EMA `.994`、2,800 更新时，跨其他损失组合平均，Top-1 主效应为 GAN +13.71 pp、Moments +11.71 pp、GSS −8.71 pp，综合分 Q 分别变化 +.43964、+.31936、+.01718。正式 V35 E 仍启用 Patch-SWD。 [R6.1 八臂明细](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)

## 1. 现有证据能确认哪些改动

| 模块 / 问题 | 已有证据 | 当前判定 | 不能外推成什么 |
|---|---|---|---|
| **E 草稿改变 P 起点** | P1 在 s=1.00 的原图 / 原图仅色度对齐 / E / E+A3 为 10.17 / 17.17 / 66.17 / 69.00%。P9c 原图+完整 A3 为 39.50%，使用 P8 调度。 | **现役路径的主要收益**。等内容下保留 A3 时，换 E 草稿仍有 +9.26～+16.86 pp。 | 适用于已测起点、权重和任务。 |
| **A3 解析起点** | V35 P1：s=.85/1.00 上 A3 相对 E 草稿 Top-1 +3.33/+2.83pp，DINO-S +.0089/+.0086；τ0=0 时 A3 不改变起点。 | **强确认当前配置有效**；A3 无参数，不属于训练模块。 | 固定旋钮比较同时改变了内容/色彩工作点，不能把全部差异写成同内容增益；也不能证明 A3=(1,1) 是唯一最优。 |
| **Stiefel Q32** | Raw / PCA / Whiten / Stiefel 的 5 类 Gram probe 为 91.33% / 95.00% / 95.67% / 20.67%；P3 与 P4 两个 seed 均支持 Stiefel 相对白化的中高强度收益。空间布局 probe 仍为 76.33%。 | **强确认“消除所测二阶 Gram 泄漏”**，并对当前训练结果有跨 seed 方向性支持。 | 不等于完全去除风格信息；P3 的 Pool C 对照有 seed 混杂，不能把 Stiefel 和 Pool C 的效应混成一个数字。 |
| **K8 场景路由** | 连续 417-D/1101-D 实例条件的 matched-C DINO-S 比离散 K8 低约 .0128；当前 K8 是生产配置。 | **部分确认**：K8 优于已试连续向量。 | 历史25臂已完成K1与零417D全量评测；新A2检验数量、场景路由和特征分量，不能将旧完成度写成缺失。 |
| **16×16 Y16/Q32 瓶颈** | 架构上 P 只在 16×16 瓶颈注入 Y16 与 Q32；更高分辨率 Q64/32×32 adapter 在已测训练中未改善 matched-C 前沿。 | **部分确认**：粗瓶颈是当前有效设计，细粒度注入未胜出。 | 历史25臂已有Q32/Y16推理置零全量读数；新A4补等内容，C3检验训练补偿，二者不同。 |
| **四分支解耦 CFG** | 单分支 CFG 蒸馏在 s100/s150 的 Top-1 分别下降 3.17/7.83pp，未通过全谱替换门。 | **强确认不能直接用当前单分支学生替代四分支教师**。 | 蒸馏同时改变了权重与训练目标；它不能代替 1B/2B/3B/4B 的冻结权重推理分支消融。 |
| **22M→44M 容量** | 同配方 C0→C2 扩容后 s150 Top-1 从约 76% 升至 91.17%；更高解析度 adapter 未继续改善前沿。 | **确认当前配方下的容量收益**。 | 不能证明容量越大越好，也不能证明所有同参数共享架构都失败。 |
| **E/P 双核 vs 单核** | Unified58M 与 E+P 比较：同 C=.50 时 Top-1 55.63% vs 76.47%；s150 74.67% vs 91.17%。 | **支持当前任务和监督下的非对称分工**。 | Unified58M 没有复刻 E 的 1-NFE 显式草稿监督，因此不是对所有共享多任务网络的普遍否定。 |
| **S10B 剪枝 decoder** | 固定 P8 latent：S10B 相对 SD-VAE 在 s=.85/1.00/1.50 的 Top-1 分别 +7.33/+12.17/+8.33 pp。 | 确认固定 latent 下的目标画派识别收益。 | R3 S3 在 s=1.00 的正确−错误目标 CSD 间隔下降 .0148，DINO-S 间隔差的区间跨零。 |
| **A0 / encoder 压缩** | A0 TRT FP16 六档通过质量非劣门；enc20 剪枝 1 pass / 4 reject / 1 inconclusive。 | **TRT 可采用，enc20 路线关闭**。 | 不能推出所有 encoder 压缩都失败；enc10 未进正式门，不称已判负。 |
| **E 的 RGB moments/GSS/GAN** | R6.1 已完成单 seed 八臂析因，含共同 E111 基线和三项逐一删除。GAN-only 的 Q 略高于完整臂，Top-1 较低。 | GAN 的 Top-1 主效应最大，GSS 的 Top-1 与内容效应方向不同。 | 缺第二共同 seed 和现役 Patch-SWD 配方复验。 |
| **P 的 S10 SWD** | 单臂 SWD-off 与现存 SWD-on 在五档 Top-1 差均含 0，s150 内容/LPIPS 更有利；训练约快 30%。 | **强候选，未成正式替换**。 | 对照跨 seed/trainer revision，不能写成同 seed 无损；SWD 不在推理路径，不影响推理速度。 |
| **训练长度 / LR / optimizer** | R6.1 18 臂、144 端点：P2500 提高 s100 Top-1 但降低 Q；P5000 多项更差；E 更长训练提高 Top-1 但不一致提高 Q。 | **确认“越久越好”不成立**，指标峰值随强度变化。 | 单 seed 密集轨迹不能产生在线早停规则或跨 seed 最优步数。 |
| **3060 compile / TRT** | compile_ps 在 E λ=.75、P s=.72 两路 750 任务通过五门；A0 TRT 六档通过；Full TRT 未完成全量质量采用。 | **确认已测编译/TRT 候选的工程收益**。 | 不能把两个点的通过外推到所有强度；Full TRT 不能仅凭测速升级。 |

主要证据入口：[V35 最终审计](../system/final/04_EVIDENCE_AND_TUNING.md)、[E-Core 证据](../system/final/01_E_CORE.md)、[P-Core 证据](../system/final/02_P_CORE.md)、[R6.1](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)、[R6 latent](../system/optimization/3060_R6_LATENT_RESULTS.md)、[3060 部署](../system/optimization/3060_DEPLOYMENT_RESULT.md)、[蒸馏结果](../system/optimization/DISTILLATION_RESULTS.md)、[R3 状态](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/EXPERIMENT_MATRIX_STATUS.md)。

## 2. 当前 25 臂冻结权重消融能回答什么

当前矩阵固定最终 V35 P8 权重、S10、test750、噪声和裁判，只改变推理时的输入、起点、原型、瓶颈条件或 CFG 分支。

| Chunk | 臂 | 能确认的贡献 | 不能确认的问题 |
|---|---|---|---|
| C1 | E full / no-Q32 / no-C64；P s=.85/1.00/1.50 锚点 | E 对 Q32、C64 的实际依赖；主锚点与历史口径对齐 | 训练时去掉 Q32/C64 是否能学到替代条件 |
| C2 | raw / raw+A3 / E+A0 / E+A1 / E+A2，共 5 新臂，复用 C1 的 E+A3 | 最终 P8 在 s=1.00 的 E×A3 完整四格及 A3 亮度、色度分量 | A3 统计拟合、训练数据规模或不同 seed 的稳定性 |
| C3 | K=1 / u_style=0；no-Q32 / no-Y16 / no-struct | K8 路由相对类均值/纯 tid 的收益；Y16 与 Q32 在推理瓶颈中的使用率 | 路由库构建、训练损失或网络容量是否是最优选择 |
| C4 | 1B / 2B joint / 3B no-wsp / 4B no-phi | 四分支 CFG 各分支与 rescale_phi 的冻结权重因果贡献 | 单分支学生在其他训练目标、数据或步数下能否恢复教师质量 |

C3 的零原型仅关闭 P 的 417-D 输入，保留目标类别和 E+A3。`no-struct` 用 `lscale=0` 同时归零进入 SPADE 的结构输入并改变条件标志，E 草稿仍使用源结构。C4 的 1B/2B/3B 保留四路前向，只改变速度场组合。1B 同时绕过 rescale，2B 使用联合 CFG，这些臂可比较质量，实际提速和 NFE 需要另外测量。 [消融实现](../../src/eval/ablation_v35_contrib.py) · [条件构造](../../exp/deploy_v35/torch_opt.py#L214)

### 已回收的 C2 六种起点

沿用 C1 的完整 E+A3 作共同基线。各点固定 P、噪声及 `s=1.00`，每臂覆盖 Test750，以下为 Cross600。

| 起点 | DINO-C | DINO-S | Top-1 | LPIPS | 相对 E+A3 的 ΔTop-1 [95% CI] |
|---|---:|---:|---:|---:|---:|
| 原图 | .7457 | .4750 | 11.83% | .2856 | −56.67 pp [−60.00, −53.33] |
| 原图 + 完整 A3 | .6901 | .4961 | 40.67% | .4989 | −27.83 pp [−31.33, −24.50] |
| E 草稿 | .5427 | .5491 | 65.83% | .5784 | −2.67 pp [−5.00, −0.33] |
| E + A1 低频亮度 | .5376 | .5523 | 67.33% | .6032 | −1.17 pp [−3.17, 1.00] |
| E + A2 色度 | .5600 | .5527 | 65.50% | .5729 | −3.00 pp [−5.00, −1.17] |
| E + A3 | .5555 | .5572 | 68.50% | .5918 | 基线 |

C1 的 E-only 在 `λ=.75` 下，移除 Q32 的 Top-1 差为 +0.67 pp [−1.00, 2.33]，移除 C64 为 −1.00 pp [−2.83, 0.83]。二者的 LPIPS 分别升高 .01137 和 .00642，区间均为正。 [3060 各臂和配对区间](data/3060_v35_ablation_full.json)

## 3. 当前训练与机制计划

当前计划包含B1–B4、C1–C4和核心seed42/43/44，均未运行。B组以共同初始化分离E Patch-SWD/GAN、VGG/CNX判别器、LCN、P S10-SWD及Pool C比例。B1增加第四格完成2×2，不能用三格估计完整交互。B3使用支持SWD的统一路径，不能把SWD-on强行放进当前R6 zero-copy；B4须贯通typed配置与sampler，不能只改未消费字段。

C组检验生产decoder的校准/剪枝/恢复、E拓扑与路由、P结构瓶颈、Stiefel rank与条件主干。生产S10B仅用L1+.5LPIPS恢复，Haar-HF参与Taylor校准；新Haar recovery是候选loss。production A0 full、中间decoder与真实latent/RGB训练缓存尚缺，官方SD0不能替代同起点对照。历史adapter/decoder结果继续保留；新受控问题不受旧“暂缓重训”建议限制。

每seed独立建立共享E/P step0与完整RNG，模型初始化、判别器子集、数据流和优化器合同均须可复核。拓扑变化无法共享全部参数，报告初始化对应范围和容量混杂。训练入口沿用`train.py --config`；不修改当前A队列使用的冻结源码。

## 4. 当前推理矩阵

历史25/25评分已核，14/25臂尚保留PNG/meta，其余11臂评分可复算而原像素不可再核。新177臂包含A1校准×起点、A2数量/路由/分量、A3 E门控、A4结构/CFG等内容曲线、A5正确/错误条件完整2×2；13代表臂生成smoke通过后已在3060 tmux全量运行，尚未完成新评分与统计。

新结果按release/checkpoint/task/referee哈希核验。曲线只在共同实测覆盖时插值，每次150-source bootstrap重算曲线并记录有效次数。推理种子不等于训练种子，Test750研发选型不等于盲测；完整实测点在每族验收后更新Pareto图。

## 5. 实验合同与判据

后续任何训练消融必须固定：step-zero 初始化、数据索引与顺序、噪声序列、teacher/cache 哈希、优化器与权重衰减、有效 batch、更新数、EMA 策略、S10 解码、test750 任务顺序和裁判版本。改变多个因素时，不把单项差直接相加。

质量判据同时看：

- Cross600：DINO-C、DINO-S、CSD Top-1、LPIPS；
- Same150：正常经过模型，不 bypass；
- 150-source paired cluster bootstrap 2,000 次；
- 关键臂的 wrong-target 控制；
- 至少两个训练 seed 或明确标注单 seed；
- 训练时间、峰值显存和实际 NFE，不与推理速度混报。

Test750 已用于开发选型，不能称为盲测；独立 Holdout 用于最终泛化声明。

## 6. 历史25臂的Infra优化与当前边界

**以下batch32、默认评分后删PNG及命令只属于历史25臂实现。当前177臂使用生成batch8、裁判microbatch16，保留全部PNG/像素hash；不在活动队列中改变精度、batch或源码。** 每小时维护使用[只读巡检脚本](../../src/infra/ablation/monitor.py)，保存全机进程、tmux、meta、评分文件、源码合同、GPU与磁盘快照；失联不代表死亡，复跑前必须核验无活动worker和其它GPU任务。

旧消融使用 `RawWriter` 写 `batch_*.pt`，虽然内部已压缩 PNG，但每臂仍约 563 MB、189 个文件，且中断后留下大块中间数据。现改为：

- `PNGWriter` 直接写 `png/<arm>/images/<task_id>.png`，`meta.json` 记录任务顺序与像素 SHA256；
- `src.eval.measure` 直接消费 PNG manifest，并按 `raw_dir` 解析相对 `png_dir`；
- 默认评测成功后删除该臂完整 PNG，只保留 `meta.json` 与 `measured/`；需要留图时显式加 `--keep-png`；
- 旧 `raw/<arm>` 在续跑时自动无损转换为 PNG，转换校验像素哈希后才删除 raw batch；
- 默认生成 batch=8，P-Core 使用 regional `torch.compile(reduce-overhead)`；
- 默认 referee microbatch=32。3060 实测同一 128-task 切片，microbatch 16 为 210.1 秒，32 为 89.1 秒，约 2.36×。

优化前生成吞吐为每 750 张 481.4 / 393.1 / 665.2 秒三个 P 臂。新 infra 的首个完整 P 臂为 420.0 秒（含首次编译），第二个为 318.3 秒（稳态）；直接 PNG 的生成阶段仍受 750 次文件写入和模型前向限制，**不宣称相对旧 raw 生成更快**。确定性加速主要来自 referee microbatch 16→32 的约 2.36×，以及评测成功后删除完整 PNG，避免磁盘长期占用。

```bash
python -m src.eval.ablation_v35_contrib \
  --out-dir runs/ablation_v35_contrib_3060 \
  --batch-size 8 \
  --referee-batch 32 \
  --compile-mode reduce-overhead
```

`tmp/ablation_v35_contrib.py` 与远端根目录脚本保留为薄 shim，活跃实现位于 `src/eval/ablation_v35_contrib.py`。

## 7. RTX 3060 历史完成度

| 实验 | 可核对的历史覆盖 | 仍缺的证据 |
|---|---|---|
| R3 B3 容量×起点 | 8/8 臂，8×750，配对统计已归档 | 更宽的强度交互和共同内容区间 |
| R6 纯 latent E 的 Huber×Haar | 4/4 训练臂，1 个训练 seed、2 条 EMA、56 份 Test750 | 第二训练 seed，RGB 损失由 R6.1 单独测 |
| R6 积分步数 | 4/6 步覆盖六档，s=1.25 加测 5 步 | 三步未测，生产默认六步 |
| V35 冻结权重贡献 | **25/25**，C1 6 臂、C2 5 臂、C3 7 臂、C4 7 臂；各臂 750 项 | 四组冻结权重消融均有评分 |

行序核验覆盖 25 个逐任务评测文件。各臂都是同序 750 项、600 跨画派和 150 同画派。C1/C2 基线使用 eager / batch 4，C3/C4 续跑使用 compile / batch 8。固定旋钮下，s=1.50 去掉 417-D 原型后 Top-1 从 90.50% 降到 68.17%，类均值达到 96.17% 但 DINO-C 降至 .3182。s=1.00 去掉 P 的 Q32 提升 Top-1 11.00 pp，同时 DINO-C 从 .5555 降至 .4203；s=1.50 的单全条件分支 Top-1 降低 25.67 pp。 [完整逐臂汇总与区间](data/3060_v35_ablation_full.json) · [R6 逐臂报告](../system/optimization/3060_R6_LATENT_RESULTS.md)
