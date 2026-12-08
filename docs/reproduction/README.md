# 复现与资产合同

已整理 V35 Final 的训练与推理规格、参数、采样和资产血缘。**当前 checkout 仍不足以保证 clone 后可从零重训**。本次工作区核验确认 V18 latent/结构缓存、V22 E teacher target pool、Pool C 和 V32 Stiefel/K8 条件缓存存在，可供当前训练入口读取。多数生成权重和研究产物位于 gitignore 路径；完整历史 teacher 轨迹、上游索引生成、原始运行环境与训练状态的逐步重建仍需单独核验。逐个资产的 presence、SHA、schema、读取入口及缺失项见[当前资产清单](ASSET_MANIFEST.md)；历史来源与原复现合同见[完整系统与复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)、[Final 配方交接](../system/final/README.md)和[清理清单](../../cleanup.md)。

## 可复现目标

| 目标 | 合同 | 当前边界 |
|---|---|---|
| 核对模型与接口 | [`src/utils/vae.py`](../../src/utils/vae.py)、[`exp/deploy_v35/pipeline.py`](../../exp/deploy_v35/pipeline.py)；输入 RGB `[0,1]`，scaled latent `encode×.18215` | CPU 文件与 checkpoint hash 检查不等于 GPU 端到端质量复现 |
| 闭集生成质量 | [冻结 test750](../../eval_protocol/tasks_750.json)，S10 解码，Cross600 与 Same150 分报，Same 不旁路 | test750 已在调参中使用，不是无触碰的最终留出集 |
| 当前部署结果 | [3060 质量门控和计时](../system/optimization/RESULTS.md)；以部署目录的版本 manifest 和测试档为准 | 通过质量门控的优化配置适用于列明机器/精度/batch，不代表异机倍率 |
| R6.1 候选研究 | [运行配置](../../configs/training/r6_1_zero_copy.json)、[R6.1 结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md) | single seed=42；不更换正式 V35 权重。R6.1 中“零复制”配置名不能当作已测完整任务数据搬移为零的证据 |
| 论文与开放域 | [论文环境/源码](../paper/README.md)、[F1 新冻结评分](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/evidence/f1_final_report.json) | fresh F1 合同已完整评分，不是历史冻结合同逐字节复现；F1 也不等同核心五画派闭集 test750 |

## 操作顺序

1. 先按 [Final 清单](../system/final/03_SYSTEM_AND_REPRODUCTION.md)核验 checkpoint、teacher/cache、训练 ID、referee、config 和源码指纹，再决定复现的是质量 checkpoint 还是从头训练。缺资产即不能声称从零复训可用。
2. 锁定任务文件及哈希、target、noise、预处理、decode、权重类型与评测器版本。先检查 shape、finite、任务顺序和 source/reference ID。
3. 按[E-Core](../system/final/01_E_CORE.md)和[P-Core](../system/final/02_P_CORE.md)的当前有效配置运行。保存 online/EMA、optimizer/scheduler、Python/NumPy/CPU/CUDA RNG、sampler state、版本与全部资产 SHA。
4. 完整 Test750 固定任务与独立 Holdout 分开记载。逐任务配对 bootstrap 按 source 聚类，不代替训练随机种子方差。保持实际测试和插值估计分开。
5. 任一新实验只在真实完成后更新[实验台账](../exp/EXPERIMENT_LEDGER.md)，并将候选与生产采用状态分栏。

仓库入口 `python train.py --config <JSON>` 只解析并启动配置，不自动准备缺失缓存、不重建原始资产，也不证明传入运行合同等同历史训练 run。训练执行边界由本次审计目标限定，本导航不代表已经启动新运行。
