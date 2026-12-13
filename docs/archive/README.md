# WEAVE 历史档案

这里只保存历史实验、版本快照、审查和清理记录，不作为当前生产结论入口。当前请从 [文档首页](../README.md) 开始。

## 分组

| 分组 | 内容 |
|---|---|
| [`historical/early-research/`](historical/early-research/) | 1111 早期考古、旧 Arch 论述 |
| [V0–V26 历史知识与运行资产退役索引](historical/early-research/V0_V26_RETIREMENT.md) | 早期研究结论、证据等级与退休二进制分组 |
| [`historical/operations/`](historical/operations/) | 1130 / 1130clean 迁移与清理快照 |
| [`historical/versions/`](historical/versions/) | V8–V35 阶段图像、报告和机器资产 |
| [`historical/experiments/`](historical/experiments/) | R6.1 / R6.3 训练与早停记录 |
| [`historical/reviews/`](historical/reviews/) | R3 论文审查、旧 PRISM 叙事 |
| [`historical/setup/`](historical/setup/) | 历史环境与安装说明 |

## Closeout coverage

[Tracked documentation disposition matrix](document_disposition_20261213.csv) covers all 171 Markdown files in the 2026-12-13 tracked `docs/` baseline. It assigns `KEEP_AUTHORITY` (10), `MERGE_INTO` (64), `ARCHIVE_REFERENCE` (83), or `OUT_OF_SCOPE` (14); `REMOVE_DUPLICATE` is an available disposition and has zero rows because no remaining tracked page was confirmed safe to remove in this pass. Each row records the baseline path and its current disposition; the matrix is an index, not a second copy of document content.

大型历史图库已冷存到仓库根 `archives/docs_ours_20261208/` 与 `archives/docs_best_20261208/`，不进入活跃文档树。

## 证据边界

部分历史链接指向未随当前 checkout 分发的原始报告、逐任务 JSON 或 checkpoint；这些条目统一回链到本页，不能据此声称资产已核验。版本号只是实验 ID，当前状态以 [消融进度](../ablation/progress.md) 与 [实验台账](../exp/EXPERIMENT_LEDGER.md) 为准。
