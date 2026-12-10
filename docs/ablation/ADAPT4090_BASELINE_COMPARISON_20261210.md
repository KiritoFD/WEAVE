# 新数据集实验：与同任务 baseline 对比

更新时间：2026-12-10。核心比较使用每个新数据集自己的固定 750 tasks、Cross600/Same150 划分、30 张/目标类测试参考、逐源排除与同一冻结 CSD/DINOv2-small/CLIP/LPIPS 裁判。表中 CSD Top-1 是五个测试参考中心相似度的 argmax 命中率；它没有最低分数或 margin 门槛，不能单独解释为肉眼风格迁移成功。Target margin 是目标中心相似度减去最强错误目标中心的相似度。

**论文首页 Pareto 风格图：**[交互 HTML](figures/adapt_p2a_r5_pareto_20261210.html) · [SVG](figures/adapt_p2a_r5_pareto_20261210.svg) · [PNG](figures/adapt_p2a_r5_pareto_20261210.png) · [复现脚本](plot_new_dataset_pareto.py)。两行对应 P2A / R5，左右分别为 DINO-C–DINO-S 与 DINO-C–CSD argmax；仅画实测点，不跨强度插值。

## P2A：十个完整历史 baseline + 新 P 强度扫描

P2A 历史方法图像与本次任务表逐项一对一映射成功：Identity、AdaIN、WCT、SaMST、SaMAM、SD-Turbo、StyleID、StyTr2、AesPA、已发表 WEAVE 各 750 张；CUT 588 张、Seedream 721 张，未纳入完整方法榜。历史 JPEG 原生 256×256；评分前用双线性缩放到 512×512，与当前评分器输入尺寸一致。这些结果不等于原生 512 模型运行，需把分辨率转换列为协议差异。

| Method / arm | N | CSD argmax | Target margin | DINO-S ↑ | DINO-C ↑ | LPIPS ↓ | CLIP-S ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity | 600 | 0.83% | -0.5092 | 0.3729 | 0.9891 | 0.0436 | 0.6277 |
| SaMAM | 600 | 3.00% | -0.3641 | 0.3863 | 0.8605 | 0.2646 | 0.6402 |
| SaMST | 600 | 22.00% | -0.2765 | 0.4063 | 0.8011 | 0.4134 | 0.6777 |
| SD-Turbo | 600 | 30.00% | -0.1589 | 0.3194 | 0.2445 | 0.6013 | 0.6638 |
| StyTr2 | 600 | 55.17% | +0.0221 | 0.4622 | 0.5407 | 0.5900 | 0.7124 |
| AesPA | 600 | 39.83% | +0.0177 | 0.4749 | 0.5165 | 0.6425 | 0.7285 |
| Released WEAVE | 600 | 17.50% | -0.2778 | 0.3979 | 0.8593 | 0.3874 | 0.6548 |
| StyleID | 600 | 21.50% | -0.1273 | 0.2506 | 0.1250 | 0.7371 | 0.6484 |
| AdaIN | 600 | 5.17% | -0.2494 | 0.2903 | 0.1571 | 0.7227 | 0.6641 |
| WCT | 600 | 19.67% | -0.1914 | 0.3029 | 0.1660 | 0.7276 | 0.6905 |
| New WEAVE P .60 | 600 | 22.17% | -0.1394 | 0.4454 | 0.8436 | 0.3285 | 0.6941 |
| New WEAVE P .85 | 600 | 52.67% | -0.0008 | 0.5130 | 0.6991 | 0.4197 | 0.7426 |
| New WEAVE P 1.00 | 600 | 69.17% | +0.0594 | 0.5460 | 0.5802 | 0.4860 | 0.7729 |
| New WEAVE P 1.25 | 600 | 91.00% | +0.1460 | 0.5789 | 0.4676 | 0.5645 | 0.8036 |
| New WEAVE P 1.50 | 600 | 98.83% | +0.2237 | 0.5955 | 0.3472 | 0.6420 | 0.8262 |

### P2A 结果怎么读

- StyTr2 是当前完整 baseline 中最强的 CSD argmax：55.17%，margin +0.0221、DINO-C 0.5407、LPIPS 0.5900。新 WEAVE P_s1.00 的 argmax 69.17%、margin +0.0594、DINO-C 0.5802、LPIPS 0.4860，四项均优于 StyTr2；配对 source-bootstrap 的95% CI均排除0。P_s.85 则有 DINO-C 0.6991、LPIPS 0.4197，内容保持更好，但 CSD argmax 52.67%、margin略负。
- AesPA 的 DINO-S 0.4749 与 CLIP-S 0.7285 较高，但 argmax 39.83%、margin +0.0177、DINO-C 0.5165、LPIPS 0.6425。新 WEAVE P_s.85 的 DINO-S 0.5130、argmax 52.67%、DINO-C 0.6991、LPIPS 0.4197，整体更平衡；AesPA 的风格相似度接近 WEAVE P_s.85，不能据此声称所有风格指标都赢。
- SaMAM 的 DINO-C 0.8605、LPIPS 0.2646 高于所有具备明显迁移的 WEAVE 档，但 argmax 只有3%、margin −0.3641、DINO-S 0.3863；它更偏保真。SaMST 为保真与迁移之间的点（DINO-C 0.8011、LPIPS 0.4134、argmax22%）。
- SD-Turbo、StyleID、AdaIN、WCT 的 CSD 分类更高于 Identity，但 DINO-C 只有0.125–0.244、LPIPS约0.60–0.74；高 argmax 没带来好的内容保持。CSD Top-1 必须与 margin、DINO-C、LPIPS和实际图像一同报告。
- 新适配 WEAVE 在该数据集的实用区间约为 P_s.85–P_s1.00：在比 StyTr2 更高的内容保持下，达到更高 argmax与风格相似度；更高强度 P_s1.25/P_s1.50 将 argmax推到91.0%/98.83%，但 DINO-C降到.4676/.3472，LPIPS升到.5645/.6420。

## R5-WikiArt：目前可比的标签匹配 baseline

仓库内旧 R5 图库大多数来自另一组五风格（Early Renaissance/Impressionism/Minimalism/Rococo/Ukiyo-e），不能映射到当前 Cubism/Expressionism/Pop Art/Romanticism/Symbolism board。严格 task ID 检查后只有旧 AesPA 与 StyTr2 各 750 张匹配；它们以 JPEG 保存，评分前维持 512×512 尺寸。StyleGallery/Qwen 尚未在这组新标签上生成同 task 输出。

| Method / arm | N | CSD argmax | Target margin | DINO-S ↑ | DINO-C ↑ | LPIPS ↓ | CLIP-S ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| AesPA | 600 | 27.67% | -0.0787 | 0.4983 | 0.7272 | 0.5082 | 0.7608 |
| StyTr2 | 600 | 32.00% | -0.0665 | 0.4786 | 0.7331 | 0.6966 | 0.7517 |
| New WEAVE P .60 | 600 | 13.83% | -0.1628 | 0.4986 | 0.8491 | 0.3157 | 0.7503 |
| New WEAVE P .85 | 600 | 19.50% | -0.1134 | 0.5285 | 0.7886 | 0.3711 | 0.7668 |
| New WEAVE P 1.00 | 600 | 28.17% | -0.0715 | 0.5573 | 0.6808 | 0.4439 | 0.7893 |
| New WEAVE P 1.25 | 600 | 48.50% | -0.0104 | 0.5686 | 0.5314 | 0.5523 | 0.8171 |
| New WEAVE P 1.50 | 600 | 69.17% | +0.0503 | 0.5679 | 0.3933 | 0.6434 | 0.8265 |

### R5 结果怎么读

- AesPA：argmax27.67%、margin−0.0787、DINO-C.7272、LPIPS.5082；StyTr2：32.00%、−0.0665、.7331、.6966。新 WEAVE P_s.85 的 argmax19.50%较低，但DINO-C.7886、LPIPS.3711更好；P_s1.00 达28.17% argmax，略高于 AesPA、仍低于 StyTr2，同时DINO-S与CLIP-S较高、内容指标处在两基线之间。P_s1.25的argmax48.50%超过两者，但DINO-C/LPIPS已降到.5314/.5523。
- 到 P_s1.25，WEAVE argmax48.50%、margin−.0104、DINO-C.5314、LPIPS.5523；它比两个 baseline 更强的分类倾向仍没有得到正的平均 target margin。P_s1.50 margin转正至+.0503、argmax69.17%，但 DINO-C降到.3933、LPIPS升至.6434。R5 的强迁移与内容保持冲突尤其明显。

## 统一协议与限制

1. 全部重评分都读取当前新 board、当前对应数据集 30 张/类的测试参考集，并逐源排除 source；不是复用历史评分。baseline PNG/JPEG统一在评分入口变为512×512。P2A历史图仍来自原生256px生成，resize无法恢复其原始细节；故表中数值是统一裁判输入而不是完全相同的模型分辨率预算。
2. 历史 baseline 的公开文档表数使用旧 evaluator/或不同 metrics 口径；本报告的 baseline 数值全部由 `src.adapt.scoring` 在同一环境、同一 750 board上重新计算。
3. P2A CUT仅588/750、Seedream721/750；未混入完整对比表。StyleShot 的历史文件名无法无歧义地覆盖 750 task，未使用。
4. StyleGallery 因 4090 无其 clone、SD1.5、DINOv2、LCM LoRA 权重而未启动。Qwen-Image-2.1-Turbo BF16 文件存在，但旧 bnb4 配置与远端软件依赖不匹配，且其新任务 adapter 尚未实测；因此本轮先用现成同任务 P2A/R5 基线得出比较，之后再补 Qwen。
5. P2A 训练 cache 为9357 train / 300 holdout且类别不平衡；P y16使用RGB转亮度路径，与released-mainline评测实现不同。这些新适配协议边界保留在主结果报告中。

## 结果文件

- 报告内随附的可复核数据：[`baseline_metrics.json`](adapt_baseline_evidence_20261210/baseline_metrics.json)、[`paired_source_bootstrap_10k.json`](adapt_baseline_evidence_20261210/paired_source_bootstrap_10k.json)，以及 [P2A task/图像 SHA manifest](adapt_baseline_evidence_20261210/p2a_legacy_task_mapping_and_image_sha256.json) 和 [R5 task/图像 SHA manifest](adapt_baseline_evidence_20261210/r5_legacy_task_mapping_and_image_sha256.json)。逐任务原始 `eval.json` 仍在4090的 `runs/adaptation_20261209/{p2a,r5}_legacy_jpegs_20261210/score_*/baseline_*/` 下。
- 对比图的PNG副本随报告位于 [P2A图](adapt_baseline_evidence_20261210/p2a_comparison.png) 与 [R5图](adapt_baseline_evidence_20261210/r5_comparison.png)；独立矢量图见本目录的 `adapt_{p2a,r5}_baseline_comparison_20261210.svg`。
- 主训练结果仍见 `ADAPT4090_RESULTS_20261209.md`。
- P2A 与 R5 的 baseline 联合图：`adapt_p2a_baseline_comparison_20261210.svg`、`adapt_r5_baseline_comparison_20261210.svg`。
