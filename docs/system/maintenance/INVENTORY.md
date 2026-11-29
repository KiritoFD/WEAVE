# 仓库结构盘点

本页是脚本生成清单的人工解读，不是迁移或删除许可。持续维护入口见[唯一维护计划](PLAN.md)；要复查原始盘点可运行：

```powershell
python scripts/maintenance/inventory.py --format markdown
python scripts/maintenance/inventory.py --format json --output runs/maintenance_inventory_<timestamp>.json
```

该命令只查看 `src/`、`exp/`、`tests/`、`docs/`、`scripts/` 及仓库根目录的文本源码/配置，排除 `.git`、数据、检查点、归档、图像目录和 junction，不会改写或删除源文件。忽略规则命中的源码通过 `git ls-files` 与限定目录遍历的差集发现。超过 1500 行的证据 JSON 单独标记，不计为代码拆分债务。目录超过 5 个文本文件仅作待检查信号。

## 实测基线

- 时间：2026-11-29 21:00（Asia/Shanghai）；HEAD：`17c71f3e72da7f60a1026f64afc101134e8c7c9a`。
- Git 跟踪路径 2,834 个；受限目录遍历枚举 27,352 个文件名；最终选取 99 个目录内的源码、配置、导航文档共 778 个，Python 629 个。二进制文件名被看见不代表其内容被读取。
- 选取范围内未跟踪文本文件 80 个，其中 **46 个当前会被 git-ignore**。README 共检查 21 个，缺失相对链接 0 个；临时文件 0 个。
- 按 1,500 行门槛发现 17 个超长文本文件，**全部是证据/配置 JSON**；超长代码/Markdown 数为 0。最长 Python 是 `docs/performance/plot_cleave_pareto.py` 1,497 行；活跃训练器 [train_common.py](../../../exp/v34_frontier/train_common.py) 1,320 行，仍低于 1,500 门槛。
- 51 个目录文本文件超过 5 个。最大的是 `tests/` 48 个，`exp/paper_evidence/` 34 个，`exp/v10/` 27 个；旧实验代次或冻结工具目录的文件多不构成拆分理由。

以上计数采用受限扫描；27,352 不代表仓库源码文件数，也不包含模型、图片和数据资产。统计快照包含当前工作区的 dirty/untracked 文件，工作区此后变化会改变计数。

## 优先调查项

1. **修复 Git 忽略 allowlist（最高）**：46 个文件不会被普通 `git add` 发现，其中 **12 个处于 R4 源依赖闭包**：10 个是 `exp/v29_biglittle` / `exp/v32_nodino` Python 模块，另两个是 R4 启动器 `run_4090.sh` 和同步脚本 `sync_4090.ps1`。先修 `.gitignore` 例外，显式检查 `git status --short --untracked-files=all`，再按文件审阅后纳入提交。生成的 `sync_manifest.json` 继续由同步工具产生，不应仅为减少告警而强制纳入 Git。仍按当前队列冻结规则，只在本地进行，绝不把改动同步到在跑的 4090。
2. **区分源码与逐任务证据**：超长 JSON 包含每任务分数与来源证据。保留原文件，后续如需提速或降噪，应另做派生索引/摘要并校验逐任务记录与哈希，不格式化或拆分原证据。
3. **以行为边界整理拥挤目录**：`exp/paper_evidence/` 有 31 个 Python 模块、10 个文件 dirty。先按评分、统计、归档、传输职责在维护计划登记，再小步移动并更新调用点/测试。该目录里还有当前未提交工作，本轮盘点没有挪动文件。
4. **训练器先减重复工作，后做物理拆文件**：最大的可运行训练文件是 `exp/v34_frontier/train_common.py`（1,320 行）和 `exp/v32_nodino/train_ecore_nodino.py`（880 行）。近期应基于基准优化可重复计算，再用行为等价测试证明；两者都在 R4 运行依赖清单内，任何重构当前只能本地检查，不可影响远端作业。
5. **拒绝为了满足“约 5 个文件”强拆历史实验**：51 个目录告警需和活跃度、文件耦合、科学复现要求一起判断。`tools/` 的钉住子包和旧版证据保持原路径；没有实测收益的目录仅登记，不迁移。

## 当前单次结果的边界

- 本盘点没有计算仓库磁盘占用、依赖树、checkpoint 身份或远端文件状态；不用它推断运行数据可删除。
- 忽略 allowlist 中的未跟踪文件可能是正在工作的新代码，也可能是过期代码。先看 Git 状态、测试、manifest/调用关系并确认责任，再提交；不要批量 `git add -f`。
- 目录数量不是软件模块边界。每一项改动须独立验证、独立提交，并将命令、耗时、行为约束写入[维护台账](PLAN.md)。
