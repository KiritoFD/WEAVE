# CLEAVE / WEAVE 研究成果审计报告

更新于 2026-12-06。

## 审计对象与证据范围

本次从根 README、文档索引、ICME LaTeX/图表、E/P/S10B 训练配方长文、R3 论文审计与 F1 final、历史考古材料、R4.1/R5/R6/R6.1 结果、机器可读评测数据、活动训练和推理源码、模型配置与 Git 提交历史抽样核验。E-Core、P-Core 与统一系统配方依据 `docs/system/final/01_E_CORE.md`、`02_P_CORE.md`、`03_SYSTEM_AND_REPRODUCTION.md`、`04_EVIDENCE_AND_TUNING.md` 及其链接的当前权重、训练入口和本地 manifest。研究机制和论文边界以 R3 证据总账及 claim rewrite 为主，R6.1 以报告、JSON ledger、配置和绘图数据源为主。

本轮没有启动训练或批量推理，没有更改任何训练、推理或评价实现，也没有更换正式权重。E/P V35 JSON 的 `--check` 只读检查均返回 `READY`；配置分别确认 Production E `disable_patch_swd=false`、Production P `disable_s10_swd=false`。R6.1 的结论按单 seed、闭集 Test750、EMA 类型和未完成密集评测范围标注。

## 当前产品状态与质量边界

当前正式闭集模型仍是 **V35 Final E/P 双核及 S10B**，生产部署限于通过其正式质量门的 3060 编译/A0 TRT 配置。R6.1 完成了 18 臂、56,700 更新、144 个 Test750 端点评测。它展示较丰富的质量与成本取舍，但没有在所有指标及强度上支配 V35。密集 P111 曲线只验证了 25/35 checkpoint，完成 50/76 个计划新增评测、0/9 个正式点复用；余下 26 个新增评测与 9 个复用核验尚未完成。其步数事后子集选择不能视作前瞻早停。

R6.3 计划文件含2026-12-04 22:19的历史执行增补，记载部分训练及online评测；其链接的结果报告和原始产物在当前checkout尚未独立核验，不能据该快照宣布全矩阵完成或生产验收。R6.1 使用 EMA .994/.996 等权重的指定读数也不能代表 online 权重动力学。旧 oriented-HF gate 在架构不同的历史日志中存在重放结果，但不能据此移植成 P-Core 停止器。

评测范围也经过区分。闭集 Cross600/Same150 是研发中使用的 test750，不是未触碰盲测。F1 Artist-Holdout-750 有 750 项、150 个源、38 位画家，是 R3 后完成的 fresh frozen 合同及逐任务评分。它可支持该新合同下的外部结果，不能被称为已经恢复的早期冻结 F1 逐字节复现。One-shot 单参考、闭集类别条件与山水三亚型评测不合并成同一个排行榜。当前山水应用源码有在制变更，但没有新山水泛化评测结果。

## 核心贡献的证据筛选

**系统主张是条件、传输和解码三阶段的选择性信息过滤。** 下列起点收益属于固定权重和指定工作点的机制证据，包含内容代价，不能替代系统主张或跨组件可加贡献。 固定 44M P、噪声和调度，P1 的原图换 E 草稿在 s=1.00 增加 56.00 个百分点，再加 A3 增加 2.83 个百分点。最终 P8 配方的 B3 对照中，完整起点增加 58.50 个百分点，固定 E+A3 的 22M→44M 扩容增加 2.67 个百分点。在 DINO-C=.61 的 P8/P9c 插值对照，完整起点增加 35.62 pp [32.20, 38.76]，保留 A3 单换 E 增加 11.33 pp [8.73, 13.88]。 [配对统计与等内容对照](exp/CLEAVE_ABLATION_AUDIT_AND_PLAN.md)

V35 冻结权重矩阵已核验 **25/25**，每臂同序 750 项。固定 s=1.00，原图换 E 草稿为 +54.00 pp，两侧都有 A3 时为 +27.83 pp [24.50, 31.33]。B3 八臂、R6 Huber×Haar 四臂和积分对照的结果单列。 [消融汇总](exp/CLEAVE_ABLATION_AUDIT_AND_PLAN.md)

1. **Stiefel 极分 Q32 压低所测二阶 Gram 源风格信号。** 五类 Gram probe 从通道白化的 95.67% 降至 20.67%，空间 probe 仍为 76.33%。满行秩时的极因子固定归一化二阶 Gram。证据支持压低该 Gram 通道，不支持“所有画风信息完全消失”；现有代码 SVD 路径也未实现论文某处写的奇异值 floor。
2. **目标定向草稿改变固定 P-Core 的起点行为。** 在固定 P 权重、噪声和推理配置的早期 P1 中，s=1.00 的目标 Top-1 从源 latent 的 10.17% 和色度匹配起点的 17.17% 升至 E 草稿的 66.17%、E+A3 的 69.00%。较新的 R3 容量×起点析因在 s=.85 的四项交互区间均跨零，在 s=1.00 只有 Top-1 与 LPIPS 交互为正。结论限于所测起点和配方，不上升为单核架构普遍不可能的因果定律。
3. **不对称 E/P 专门化覆盖不同编辑区域。** E 可作为一次前向独立路径，P 承担更强重绘。固定 P 的草稿对照、V34 同配方容量对照及 58.04M Shared Flow 控制共同支持当前 E+P 方案。Shared Flow 训练目标未与 E 一致，因此结果不证明任意共享骨干都不可行。跨核 latent 在 λ=.60 / s=.60 邻域 RMSE .1935，显示路径存在离散跳变。
4. **A3 以零可训练参数校准重绘起点。** 在既定运行点，相比 E 草稿不加 A3，s=.85/.1.00 的 DINO-S 约增加 .0089/.0086，CSD Top-1 增加 3.33/2.83 个百分点。起点/颜色变化可能同时影响内容，test750 也曾用于闭集选择，不能称为没有取舍或未触碰泛化。
5. **S10B 证明 decoder 替换会改变生成评测响应。** S10B 为约 10.66M 参数，较 49.49M 原 decoder 减少 78.5%。固定 P8 latent 时目标 Top-1 在 s=.85/1.00/1.50 分别提高 7.33/12.17/8.33 个百分点；3.43× 独立解码速度来自早期 P2 计时，不是同一批 P9b 测得。DINO-C、重建和其他指标存在取舍，frequency 读数没有单独识别因果中介。

训练损失和动力学是对这些贡献的约束证据。R6.1 E111→E110 删除 GAN 使 2800 步纯训练从 18.85 降至 15.05 分钟，指定 λ=.75 Q 从 6.40166 降至 6.26589，Top-1 从 43.33% 降至 30.83%。R6.1 E 消融关闭 Patch-SWD；Production E 配方仍启用 VGG 与 ConvNeXt/RGB Patch-SWD。GAN-only 的 Q 略高于 E111，却分类率较低。P2500 比 P111 少约 11.4 分钟，在 s=1.00 Top-1 高 6 个百分点、Q 低 .04499。P5000 在 s=1.00 的 Q 与 Top-1 低于 P111，但 LPIPS .60383 高于 .59182，方向更差。最佳取舍依指标与推理强度而异，RGB 损失没有被一个点估计证明可普遍删除。

## 文档整理结果

- 根 [README](../README.md) 承担读者入口和证据界限。
- [docs 首页](README.md) 提供按问题检索的架构、模型、方法、理论、实验、工程、复现、论文和展示入口。
- 新增中文方法和理论权威说明覆盖 Q32、E→A3→P、A3、Pool C、S10B、Flow Matching source-lock、指标取舍及 R6.1 动力学。
- 模型组件和工程目录入口指向详细 Final 配方长文，避免抄出第二套相互漂移的参数。
- [实验台账](exp/EXPERIMENT_LEDGER.md)覆盖历史考古、R3 与 R6 代表问题，[负结果页](exp/negative-results/NEGATIVE_RESULTS.md)说明被否定的具体设置和不应扩张的结论。
- [最佳配方](exp/BEST_RECIPES.md)是当前配方摘要入口；详细权威训练、数据与资产合同仍由 Final 四份交接文档维护。

旧 `docs/archive/historical/early-research/Arch/README.md` 为大小写冲突造成的工作区误覆盖曾短暂写入新架构摘要。源文件不受 Git 跟踪，已通过 Codex 会话记录恢复原文，并移入独立 `docs/architecture/` 的新数据流和接口文件避免冲突。回收的被覆盖版本副本留在任务工作区的 `tmp/current_arch_readme_recovery.md`，恢复源文本副本在 `tmp/original_readme_recovery.md`。恢复后原文件与记录副本的字节比较一致，均为 16,888 bytes，SHA256 为 `12d72ea35169bf9cabe38493b2107fa1e139683bb00ca7f4f2d84ba3788d3b4e`。这次意外覆盖不会伪装成未发生。

## 最佳配方入口

Production、Best observed 与 Recommended next 应在[唯一配方摘要](exp/BEST_RECIPES.md)分别维护。当前报告源记载如下。

| 模块 | Production | 证据仍应注意 |
|---|---|---|
| E-Core | 11,131,268 参数，2800 updates，EMA β=.994，effective batch 96，micro 32×3，pixel micro 4；Production 含 Moments、VGG 与 ConvNeXt/RGB Patch-SWD、GSS、LCN 和渐入式 GAN | 当前 V18/V19/V22 cache 已核验存在；上游 KNN、历史训练环境和 optimizer/RNG 训练状态仍不足以逐字节重建原训练 |
| P-Core C2 | 44,540,532 参数，3500 updates，EMA β=.996，batch 128，学习率 3e-4、200 步 warmup，Pseudo-Huber δ=.05 与 Y16；生产 recipe 还有稀疏 S10 endpoint Patch-SWD | 有效配置与 micro 在特定训练机由 tier 决定；保存的 C2 report 未记录当次 micro。SWD-off R6.1 不能直接替换 C2 |
| Conditioning | 灰度 ConvNeXt Q32 Stiefel 布局条件、K8/417-D 闭集风格库 | 20.67% 是所测 Gram probe，不是全风格不变 |
| A3 | 零可训练参数，α_y=α_c=1 的解析目标亮度/色度起点 | 统计按训练 core 拟合；前期 test750 校准边界需披露 |
| Decoder | S10B 10,657,943 参数，scaled latent 经 `decode_s10`，内部恢复 0.18215 比例并调用 checkpoint PQC 一次 | S10 统一研究协议有传统重建指标代价 |

One-shot 正式基线为 V36 P+A3，V37 E0/E1 没有取代。R6.1 P2500/E001/E4000 等各自在特定 Q、Top-1 或成本读数更高，均为候选；不以其单一最佳读数覆盖生产。当前工作区已存在 V18 latent/结构缓存、V19 foundation、V22 clean E teacher pool 与 Pool C；[资产清单](reproduction/ASSET_MANIFEST.md)记录了路径与哈希。V20 core KNN bank 仍缺，限制上游条件缓存重建；生产 EMA checkpoint 也不含在线权重、optimizer、scheduler、RNG 和 sampler 状态。现有文件与配置通过路径/合同预检，不等于能从 Git clone 完整复原历史训练过程或逐字节重建生产权重。

## 已交付内容与验证范围

| 交付 | 当前状态 | 验证边界 |
|---|---|---|
| 文档知识体系 | `docs/README.md` 与 architecture、model、method、theory、exp、engineering、reproduction、paper、presentation 导航已建立；唯一配方摘要、实验台账、负结果和机器索引已有文件 | 2026-12-05 对 42 份活动正文运行局部链接审计，315 个相对链接无缺失；不代表全仓所有历史/第三方链接均有效 |
| 机器实验索引 | `docs/exp/data/experiment_index.json` 有 7 个主题、20 个实验 | 55 个证据路径存在；必需字段、状态枚举与唯一 ID 检查通过。审计未重算旧实验数值 |
| 中文论文稿 | Markdown、HTML 与 6 页 PDF | 消融节直接给出控制条件和指标，山水节包含 10 张照片的四方法对照 |
| 中文可编辑演示 | 24 页 PPTX 和 PDF 预览 | 第 19–20 页展示山水对照。11 张可编辑图表及其工作簿、24 页备注通过包结构校验，PDF 预览由最终 PPTX 渲染 |
| 性能图 | `src/research_assets/plot_pareto.py`、All750/Cross600矢量图、PNG、双页PDF、HTML与Pareto工作点JSON已更新 | All750 E λ=.75 Q=6.848799、P s=.65 Q=6.995913；Cross600 E λ=.75、P s=.68。速度面板各含每条分支一个最高Q离散点，不连接强度扫描。SaMST在质量图左下框外保留真实读数；Cross600 Identity基线为实测0.5%，All750为20%。论文balanced log-composite与本图负对数Q不同，不互换 |
| 实验/资产审计 | R3、R4.1、R5、R6/R6.1、F1 与部署材料分别保留协议范围；当前资产清单记录本地现状与缺失项 | Git 跟踪的 `docs/archive/historical/` 只含部分子树；未随当前工作树分发的逐臂报告、checkpoint、逐任务行或运行 manifest 以明确缺项记录，现存考古摘要不代表逐任务重算。F1 fresh 合同是新重建评估，不是旧合同字节级复现 |
| 训练预检 | E/P V35 JSON 的 `python train.py --config ... --check` 均返回 `READY` | 仅验证 schema、trainer 合同及所需资产路径；没有启动训练或 GPU 评价，不能称为复训/训练验收 |

新封面图是研究概念插画，不是 CLEAVE 输出案例。演示定性样例的逐图出处应以实际 source task、checkpoint、decoder 和任务域清单核验；旧文档曾链接的 `icme2027/fig_final_picks_v2/README.md` 当前不存在，不能把该路径当作已核实的 gallery manifest。

本轮还修正了 P3/P4 的 seed 表述：P3 Q0 复用 C2（20261334），Q1/Q2/Q3 重训（20261135），所以 Stiefel/白化及 15%/0% Pool C 比较均有训练 seed 混杂；P4 R0/R1 共用 20262134，提供同 seed 的归一化方向复核。图像 source-cluster CI 不包含训练 seed 方差，不能把 P3/P4 合称为两个严格同 seed 因果复现。

## 最终验收状态

本次文档与图表交付已完成局部内容、链接、数据字段、报告页数和演示包/布局验收。42份活动正文中315个相对链接无缺失；实验索引7主题/20实验/55个证据路径检查通过；V35 E/P配置预检均为 `READY`。图表与本轮重新生成的报告和演示中嵌入图一致。全仓历史链接、缺失的历史归档/原始任务数据仍超出局部链接审计覆盖；训练 `READY` 不等于历史复现、生产重训或完整外部效度。

最终运行全仓 `pytest tests/test_markdown_links.py tests/test_no_absolute_paths.py` 得到 **2 passed、2 failed**。相对链接测试扫描了归档与临时文档，其中部分目标是未随当前工作树分发的 `historical/versions/v8–v35` 报告和原始数据；绝对路径测试扫描全仓研究脚本和路径合同。此全仓结果与上面限定于42份新活动正文的315-link审计范围不同，不能写成所有 Markdown 或绝对路径债务均通过。
