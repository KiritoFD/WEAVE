# P2A 与 R5-WikiArt：当前实验结果与停止状态

更新时间：2026-12-10。本文汇总 4090 上已完成的新数据集 WEAVE 主实验、可匹配的历史 baseline 复评分，以及用户要求停止 GPU 使用时的 Qwen-Image-2.1-Turbo 部分运行状态。这里的“当前”仅指本报告列出的已核对产物和停止快照；Qwen 部分不是完整评测。

## 已完成的 WEAVE 主实验

P2A 与 R5-WikiArt 均完成 P-Core 3500 步、self-distillation teacher 7500 pairs、E-Core 2800 步，并对每个数据集的 750 个固定任务进行九臂生成和评分（Cross600 + Same150），总计每数据集 6,750 张评分图。P 模型为 EMA .996，E 模型为 EMA .994。P2A 原始画作是 256 px，训练及本次评分使用 512×512 输入；因此不能把结果称为原生 256 px 推理。

下表列出跨风格 Cross600 的关键强度点。CSD Top-1 是目标测试参考中心中的五类 argmax 命中率；它没有最低置信度或 margin 门槛，不等同于人工视觉成功率。DINO-C 越高表示内容特征保持较好，LPIPS 越低表示感知差异较小；这些指标需要结合解读。

| 数据集与模型 | CSD Top-1 | DINO-S | DINO-C | LPIPS | Target margin |
|---|---:|---:|---:|---:|---:|
| P2A P s=0.85 | 52.67% | .5130 | .6991 | .4197 | −.0008 |
| P2A P s=1.00 | 69.17% | .5460 | .5802 | .4860 | +.0594 |
| P2A P s=1.25 | 91.00% | .5789 | .4676 | .5645 | +.1460 |
| P2A P s=1.50 | 98.83% | .5955 | .3472 | .6420 | +.2237 |
| R5 P s=0.85 | 19.50% | .5285 | .7886 | .3711 | −.1134 |
| R5 P s=1.00 | 28.17% | .5573 | .6808 | .4439 | −.0715 |
| R5 P s=1.25 | 48.50% | .5686 | .5314 | .5523 | −.0104 |
| R5 P s=1.50 | 69.17% | .5679 | .3933 | .6434 | +.0503 |

强度增加会提高两套数据的风格分类倾向，同时降低内容保持。P2A 在 s=1.00 已有较好的分类率和正 target margin；s=1.50 的 98.83% Top-1 与 DINO-C .3472、LPIPS .6420 同时出现。R5 的 s=1.25 Top-1 已高于可匹配历史方法，但平均 target margin 仍为 −.0104；到 s=1.50 margin 才转正，内容指标也进一步下降。R5 E-Core 的 Cross600 Top-1 只有 8.67%–26.50%，适配控制弱于 P-Core。

## 与已匹配 baseline 的比较

配对区间按 600 个 Cross 任务计算，并以 150 张 source 图像为 cluster 重采样；区间描述的是这套固定测试任务内的配对差异。

P2A 的可比历史图覆盖 10 个完整 750-task baseline。WEAVE P s=1.00 相对其中最强 CSD Top-1 的 StyTr2（55.17%），Top-1 高 14.00 个百分点（95% CI [9.67, 18.33]），target margin 高 .0373 [.0223, .0533]，DINO-C 高 .0395 [.0185, .0605]，LPIPS 低 .1040 [−.1114, −.0968]。这些配对区间均不跨零。此强度下，现有证据支持 WEAVE 在这套 P2A board 和裁判上的多项指标优于 StyTr2；它不证明对所有方法或数据域都占优。P s=0.85 的内容保持更高（DINO-C .6991、LPIPS .4197），但其 CSD Top-1 与 StyTr2 的差异区间跨零。继续增至 s=1.25/1.50 会显著牺牲内容保持。

R5 目前只有 AesPA 与 StyTr2 各有完整且标签匹配的 750-task 结果。P s=1.00 相对 AesPA 的 Top-1 差为 +0.50 个百分点（95% CI [−3.83, +4.83]），相对 StyTr2 为 −3.83 个百分点（[−8.00, +0.33]）；两区间都跨零，target margin 差异也跨零。因此该档没有可确认的 Top-1 优势。它的 DINO-S 更高、LPIPS 更低，但 DINO-C 低于这两个 baseline，表现为更明显的内容改动。P s=1.25 相对 AesPA/StyTr2 的 Top-1 分别高 20.83/16.50 个百分点，配对区间分别为 [15.83, 25.83] 和 [11.83, 21.17]；与此同时原始 target margin 仍为负，DINO-C 分别低 .1957/.2017。LPIPS 相对 AesPA 高 .0441（较差），相对 StyTr2 低 .1443（较好）。这不是对两个 baseline 的全面支配。

因此，现有匹配结果呈现数据集差异：P2A 在 P s=1.00 对 StyTr2 的分类、内容与 LPIPS 指标有一致优势；R5 的 P s=1.00 没有确定的 Top-1 胜出，s=1.25 的分类倾向增强但伴随内容损失。不能把两个数据集合并成“新数据集上全面领先”的结论。

## 数据集与协议限制

- P2A 实际 cache 为 9,357 train / 300 holdout，类别不平衡，不是原计划的 540/50 平衡抽样。该 9,357 张训练池里有 53 张与 Test750 source 字节和像素都相同、但文件路径不同的图；五张冻结训练参考图本身没有与测试库重叠。这个数据划分问题会限制泛化解释。
- R5 的 4,400 张训练图没有与 150 张测试 source 的路径、字节或像素重复。P s=1.50 对 Romanticism 和 Symbolism 的 CSD Top-1 分别为 48.33% 和 55.00%，是该高强度点的较弱类别；这是观测到的短板，不能据此确定成因。
- 本次 P-Core y16 条件由 512 px 源 RGB 转亮度后下采样，与训练 cache 一致；它与 released-mainline 的 `project_latent_y16_lcn` 评测分支并非字节级相同。
- P2A 历史 baseline 图原生为 256×256，评分时双线性缩放至 512×512；统一了裁判输入尺寸，没有统一模型生成分辨率预算。R5 旧库中多数风格标签不匹配当前类别，故不纳入榜单。
- StyleGallery 没有在这两套新 board 上生成结果。Qwen 的 424 张部分输出没有评分，不能拿来与 WEAVE 作质量比较。

## Qwen-Image-2.1-Turbo 停止快照

用户要求停止 GPU 使用后进行的只读核验记录为：队列状态 `FAILED p2a_generate`，时间 2026-12-10 09:22:10 +08；P2A 日志最后到 `p2a_0423`，journal 有 424 条连续、唯一的 task 记录（`p2a_0000`–`p2a_0423`），包括 Cross339、Same85，覆盖 85 个 source。424 张对应 PNG 均存在。没有 `generation.json` 完成标记，也没有 `eval.json`；R5 Qwen 输出目录不存在、0 张。Qwen queue tmux 和 worker 当时均不存在；4090 为 2,619 MiB 显存占用、0% 利用率，对应保留的 DiT 常驻服务。小时巡检 automation 已禁用。

`FAILED` 是队列记录的状态值；现有记录不能判定它是软件故障，也不能改变用户要求停止 GPU 的事实。Qwen 的两张本地 smoke PNG 不构成全量评测。424 张部分 PNG 未完整回收到本机；未回收 Qwen 权重或 raw 数据。只读停机快照的结构化副本在 [`qwen_stop_state_20261210.json`](adapt_baseline_evidence_20261210/qwen_stop_state_20261210.json)。此前有一次误操作创建了一个远端 CPU tar 包并尝试 SCP；传输已取消，本地有一个 54 MB 未完成 tar，未用于评分。当前不得声称 Qwen 胜过或落后 WEAVE。

## 文件证据

- 本文引用的主实验数值与逐臂区间：[`p2a_metrics.json`](../../runs/adaptation_20261209/p2a_metrics.json)、[`r5_metrics.json`](../../runs/adaptation_20261209/r5_metrics.json)。
- baseline 复评分与配对 source-bootstrap：[`ADAPT4090_BASELINE_COMPARISON_20261210.md`](ADAPT4090_BASELINE_COMPARISON_20261210.md)、[`baseline_metrics.json`](adapt_baseline_evidence_20261210/baseline_metrics.json)、[`paired_source_bootstrap_10k.json`](adapt_baseline_evidence_20261210/paired_source_bootstrap_10k.json)。
- 训练、分辨率、y16 与 cache 细节：[`ADAPT4090_RESULTS_20261209.md`](ADAPT4090_RESULTS_20261209.md)。
- 独立主实验图：[`P2A Pareto`](adapt_p2a_pareto_20261209.svg)、[`R5 Pareto`](adapt_r5_pareto_20261209.svg)。
- Qwen 专项状态与固定训练参考集：[`ADAPT4090_QWEN_TURBO_20261210.md`](ADAPT4090_QWEN_TURBO_20261210.md)、[`P2A refs`](adapt_baseline_evidence_20261210/p2a_qwen_train_refs.json)、[`R5 refs`](adapt_baseline_evidence_20261210/r5_qwen_train_refs.json)。
