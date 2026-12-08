# CLEAVE / WEAVE

**CLEAVE 用三阶段选择性信息过滤，在保留内容结构的同时改变源图画法。** 条件阶段以 Stiefel Q₃₂ 约束二阶风格泄漏；传输阶段由 E-Core、解析 A3 与 P-Core 分工完成轻编辑和强重绘；解码阶段以轻量 S10B 恢复画面。高内容请求从 E 直接解码，重绘请求执行 `E→A3→P`；两条闭集路径都只需目标画派标签，在 RTX 4090 批量实测为 30.2–69.8 ms/图。各阶段的质量收益、内容代价与证据边界见[消融审计](docs/exp/CLEAVE_ABLATION_AUDIT_AND_PLAN.md)。

- **中文通俗论文（推荐先看）**：[CLEAVE 中文技术报告 (Markdown)](docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.md) · [中文版 PDF](docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.pdf)
- **架构与数学原理**：[系统架构](docs/architecture/README.md) · [模型组件](docs/model/README.md) · [方法](docs/method/README.md) · [理论边界](docs/theory/README.md)
- **当前消融**：[计划](docs/ablation/plan.md) · [进度](docs/ablation/progress.md) · [结论](docs/ablation/conclusions.md) · [训练合同](docs/ablation/training_contract.md)
- **英文学术论文（ICME 2027）**：[paper.tex](icme2027/paper.tex) · [paper.pdf](icme2027/paper.pdf)

![CLEAVE 在 WikiArt Cross600 上的 Pareto 质量与推理速度前沿](docs/presentation/figures/pareto_overview_cross600.png)

## 一、问题本质：260× 扩容悖论与三条“偷渡通道”

在受控的 WikiArt 五大画派潜空间流匹配实验中，我们将同一生成网络从 `0.13M` 扩大 **260 倍**至 `34.2M`：无条件生成的画派准确率从 **`20.0%` 飙升至 `49.3%`**，但跨画派编辑（原图加噪 `τ₀ = 0.7`）的目标 Top-1 却从 **`10.67%` 跌至 `6.67%`**，近 **`59%`** 的输出被锁死在原画派。这证明：**“更多容量往往优先用来记住并复原错的信息”**。原画风格正经由三条隐蔽通道偷渡进输出：

1. **条件通道（二阶隐形指纹）**：即便原图转灰度并做逐通道标准化，特征通道间的二阶协方差（Gram 矩阵）仍以 **`95.0%–95.7%`** 的探针准确率泄露原画风。
2. **轨迹通道（起点源锁定 + 高分跳连互搏）**：直接从原图加噪出发会滑回原画流形（**Source-Lock**）；同时，轻度改色依赖 `64×64` 高分跳连保边，深度改笔触必须打破旧纹理，单一网络无法兼顾两者。
3. **解码通道（大解码器的写实执念）**：`49.49M` 通用 SD-VAE 解码器习惯把潜变量往自然照片高频细节还原，无形中冲淡艺术画风。

## 二、我们模型设计上真正做对的四件事（四大核心创新）

| 四大核心创新 | 直击哪条病根 | 极简架构做法 | 实测因果收益 |
| :--- | :--- | :--- | :--- |
| **1. 目标风格草稿与解析起点 (`E → A3 → P`)** | 从原图出发容易保留原画派 | E-Core 单步输出草稿，A3 对齐低频亮度和色度，P-Core 从加噪草稿重绘 | 最终配方固定 s=1.00 时完整起点 **+58.50 pp**，固定 E+A3 的 22M→44M 扩容 **+2.67 pp** |
| **2. 结构条件过滤 (`Stiefel Q₃₂`)** | 灰度特征仍携带二阶 Gram 风格信号 | 冻结 ConvNeXt 提取灰度特征，做 Stiefel 极分解 | WikiArt 五类 Gram 探针由白化的 95.67% 降至 20.67%。P4 共同 seed 对照的 Top-1 **+6.67 pp** |
| **3. 编码“留足”、解码逆向“瘦身” (`A0 + S10B`)** | 通用大解码器过度脑补写实纹理冲淡画风 | 艺术微调编码器 `A0` 保持完整（剪枝 `20%` 挂掉 4/6 门控）；解码器做 **78.5% Taylor 结构化参数剪枝**（`49.49M → 10.66M` **S10B**）+ L1/LPIPS 恢复（非教师蒸馏） | 字节级相同潜变量下，`s=.85/1.00/1.50` 目标 Top-1 反升 **`+7.33 / +12.17 / +8.33 pp`**，解码提速 **`3.43×`** |
| **4. 离线画派先验 + 减法审计** | 在线参考扩散需要逐图读取参考，复杂模块也可能保留错信息 | 离线预烘焙画派统计；用 357 个实测工作点检验类均值、结构输入、CFG 与训练损失能否删减 | 类均值在等内容 Top-1 优于 K8 **+2.46～+3.20 pp**；`no_struct s=1.25` 在四个 Cross600 轴上支配生产 `s=1.50`，但当前仍未实现真正两分支提速 |

**目标导向起点的机制证据。** 在历史 P8/P9c 对照中，固定 44M P-Core 和重绘强度，原图起点换成 E 草稿，Cross600 Top-1 从 10.17% 升至 66.17%，加 A3 后为 69.00%；在等内容 DINO-C=.61 的曲线对照中，完整起点相对原图提高 35.62 个百分点。这是指定权重与协议下的起点作用，不与其它阶段的独立收益相加。新 A 矩阵与历史部署消融的权重、工作点及统计另见[消融结论](docs/ablation/conclusions.md)。

![CLEAVE 三重选择性信息过滤与双核分工整体架构](icme2027/figures/fig3_prism_architecture.png)

## 三、核心实测结果一览

### 1. WikiArt 五大画派主基准（`Cross600`，冻结外部裁判）

| 方法与范式 | 推理需参考图？ | 生成/解码参数 | 推理速度 (4090) | DINO-C ↑ | DINO-S ↑ | CSD Top-1 ↑ | LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **StyTr²**（前馈） | 是 | `35.4M` | `3.0 s` | `0.7023` | `0.4074` | `39.50%` | `0.7386` |
| **Seedream 4.5**（商业闭源 API） | 是 | 闭源大模型 | `20.0 s` | `0.7343` | `0.3885` | `37.33%` | `0.5202` |
| **StyleShot**（微调扩散） | 是 | `~1.2B` | `24.5 s` | `0.3569` | `0.5750` | **`92.62%`** | `0.7697` |
| **StyleGallery**（在线检索扩散） | 是 | `~1.5B` | `30.4 s` | `0.6113` | **`0.5604`** | `52.50%` | `0.5576` |
| **CLEAVE `E` 独立 (`λ=0.75`)** | **否（预烘焙）** | `11.1M + 10.7M` | **`30.2 ms`** | **`0.7204`** | `0.4671` | `45.33%` | **`0.4734`** |
| **CLEAVE `E→P` (`s=0.85`, 平衡档)** | **否（预烘焙）** | `55.7M + 10.7M` | **`69.8 ms`** | `0.6514` | `0.5261` | `57.83%` | `0.5473` |
| **CLEAVE `E→P` (`s=1.00`, 标准档)** | **否（预烘焙）** | `55.7M + 10.7M` | **`69.8 ms`** | `0.5502` | `0.5597` | `69.67%` | `0.5960` |
| **CLEAVE `E→P` (`s=1.50`, 强重绘)** | **否（预烘焙）** | `55.7M + 10.7M` | **`69.8 ms`** | `0.3435` | **`0.5919`** | **`91.17%`** | `0.7233` |

- **同内容对比 StyleGallery（`DINO-C = 0.6113`）**：CLEAVE 闭集插值 CSD Top-1 为 **`62.52%`**（**`+10.02 pp`**），且推理快 **435–1,000×**、无需上传参考图；在单图风格相似度 `DINO-S` 上为 `0.5394`（`-0.0210`），两者如实分列，不合并为“全指标支配”。
- **未见源画家盲测（复建 `Artist-Holdout-750`，38 位未见画家）**：闭集 `P` 相对 StyleGallery 同内容目标 Top-1 差 **`+10.24 pp`**（`[+6.81, +13.44]`）；`s=0.85 / 1.00` 达 `63.07% / 72.40%` Top-1（比错目标高 `+61.20 pp`）。
- **消费级 RTX 3060 (12 GB) 实时部署**：单图显存 `<1.4 GB`；纯 PyTorch `torch.compile` 达 **`12.31 img/s`**（`E` 独立 B2）/ **`5.49 img/s`**（`E→P` B4），叠加 `A0 TRT FP16` 达 **`16.35 / 6.22 img/s`**（B4），6 档全部通过 `test750` Bootstrap 非劣质量门控。

### 2. 跨文化零交集泛化：真实风景照 → 中国传统山水画（三子画风）

全程**从零随机初始化、关闭 SWD、零 DINOv2、仅训练“风景照 → 三子画风”**（严禁画作间互转）：
- **打破几何崩塌（单槽 200 风景照）**：冻结西画模型内容塌陷（`DINO-C = 0.2896, S = 0.7079`），CLEAVE 从零专训后 `E→P (s=0.65)` 提升至 **`C = 0.6661 / S = 0.6111`**，`E (λ=0.75)` 达 **`0.6146 / 0.6460`**。
- **三子画风精准分离（450 项未见风景照 × 3 画派，轻配 `P=22.3M / E=11.1M`）**：经 `dhash ≤ 4` 去重、Qwen3-VL-8B 分类与朱红印章保护自适应去黄清洗（V1 → V3）后，三类 CSD Top-1 分别跃升至 `E λ=0.75` **`73.56%`**（`C=0.6058`）、`E→P s=0.85` **`85.11%`**（`C=0.4921`）、`E→P s=1.00` **`90.22%`**（**水墨 `100.0%` / 浅绛 `72.7%` / 青绿 `98.0%`**）。该 450 项 3-way 结果不与 WikiArt 600 项 5-way 直接比较，训练墙钟不计入推理速度。

## 四、主要边界与诚实说明

- **预烘焙闭集 vs 开放域单参考**：离线预烘焙是 CLEAVE 达到 30–70 ms 实时的核心原因；独立开放域原型 **CLEAVE-One（V36）** 在未见 Core-5 画派上已实现强参考控制（`54.83%` Top-1 vs 错参考 `4.17%`），但在同参考实例 `Inst-DINO-S / Inst-CSD` 上仍落后在线扩散 StyleGallery。
- **双核交接连续性**：独立 `E-Core`（`λ≤0.75`）与 `E→A3→P`（`s≥0.85`）在交接带存在一定潜空间跳变（`RMSE = 0.1935`），当前不宣称“无缝连续”。
- **实际前向评估口径**：重绘路径名义 6 步 DPM-2M 含首步中点修正，精确执行 **`7 × 4 = 28` 次条件 `P` 评估 + `1` 次 `E` 评估 = `29` 次评估**。
- **减法审计的边界**：`K=1`、`no_struct`、SWD-off、VGG-only 与 LCN-off 是已测候选，不自动替换生产权重；`no_struct` 仍执行四分支，不能写成已实现 2× 加速。

## 五、文档导航与复现入口

- **中文通俗论文**：[CLEAVE 中文技术报告 (MD)](docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.md) · [PDF](docs/presentation/CLEAVE_TECHNICAL_REPORT_CN.pdf) · [演示材料目录](docs/presentation/README.md)
- **架构、模型与数学理论**：[系统架构](docs/architecture/README.md) · [数据流](docs/architecture/DATA_FLOW.md) · [组件实现](docs/model/README.md) · [算法与损失](docs/method/README.md) · [理论边界](docs/theory/README.md)；[Arch 历史专题](docs/archive/historical/early-research/Arch/README.md)保留原论述及其适用范围。
- **当前消融与训练合同**：[完整计划](docs/ablation/plan.md) · [运行进度](docs/ablation/progress.md) · [实测结论](docs/ablation/conclusions.md) · [训练合同与恢复记录](docs/ablation/training_contract.md)
- **英文论文（ICME 2027）**：[paper.tex](icme2027/paper.tex) · [paper.pdf](icme2027/paper.pdf)
- **完整文档索引与实验账本**：[文档总导航](docs/README.md) · [实验台账](docs/exp/EXPERIMENT_LEDGER.md) · [负结果汇总](docs/exp/negative-results/NEGATIVE_RESULTS.md) · [当前最佳配方](docs/exp/BEST_RECIPES.md) · [R6.1 全量结果](docs/archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) · [R3 科学证据总账](docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md) · [整体系统报告](docs/system/OVERALL_REPORT.md) · [性能台账与绘图](docs/performance/README.md)
