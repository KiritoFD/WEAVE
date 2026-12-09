# 评价协议与证据边界

本页定义闭集质量评价、部署门控和跨协议结果的汇报方式。逐实验数值放在[统一实验台账](EXPERIMENT_LEDGER.md)；模型配方与权重身份见[配方索引](BEST_RECIPES.md)，对应采用的V35 Production合同及研究候选另行分栏。不同报告可能使用相同的 `test750` 任务但不同噪声、调度或模型，必须按实际运行合同核对。

## 1. 闭集 `test750`

权威任务清单是 [`eval_protocol/tasks_750.json`](../../eval_protocol/tasks_750.json)，本地 SHA256 为 `8b578c2bc421f954fba2d76c64ed763d1a91c01522c29181d88f1231b83bbb12`。文件当前有 750 个唯一 task ID，含 150 张源图各自对应五个目标画派，Cross600 为 600 个源、目标不同的任务，Same150 为 150 个源、目标相同的任务。风格 ID 顺序为 Early Renaissance、Impressionism、Minimalism、Rococo、Ukiyo-e，对应 `0..4`。[`eval_protocol/references_v1.json`](../../eval_protocol/references_v1.json) 收录每派 30 个参考作品，共 150 个，和测试任务源作品分离。源码会核验每张源图的作品身份和目标标签；不应自行重排 task ID 或重建 reference bank。

主报告对 Cross600 求质量均值，并把 Same150 单独报告。需要 All750 时明确给出它是 `0.8×Cross600 + 0.2×Same150` 的任务加权均值。Same150 反映同画派重建行为，不能与 Cross600 合并后替代风格迁移读数。

| 指标 | 本仓库定义 | 解读边界 |
|---|---|---|
| DINO-C | 输出与源图 DINOv2-small CLS embedding cosine similarity | 内容代理，不能单独等价于几何保真 |
| DINO-S | 输出与目标画派冻结参考 bank 的最大 DINOv2-small CLS cosine | 参考集依赖的风格相似度，不是笔触真值 |
| CSD Top-1 | 官方 CSD ViT-L 的 5 个目标画派原型中，目标类得分是否排名第一 | 闭集标签识别率，不表示任意参考迁移 |
| CSD margin | 目标原型分数减去最高非目标原型分数 | 目标优势大小 |
| LPIPS | AlexNet LPIPS，输出与源图的感知距离 | 内容差异/感知变化，不能解释为生成自然度 |
| CLIP-S / Affinity | 输出的 CLIP 相似度与目标类冻结原型；Affinity 为报告定义的组合指标 | 与 DINO-S、CSD 不互换 |
| Q | `-log(exp(-10·mean(DINO-C))+exp(-15·mean(DINO-S)))`，先在 Cross600 上分别平均 C/S 再合成 | 综合内容—风格标量，不等同 Top-1 |

唯一实现以 [`src/eval/measure.py`](../../src/eval/measure.py)、[`src/eval/metrics.py`](../../src/eval/metrics.py) 和 [`src/eval/pareto.py`](../../src/eval/pareto.py) 为准。评价器会检查 task 数量、task ID 重复、五风格打分向量及 `dino_s` 与目标类分数一致性。完整验收需保持任务顺序及 Cross/Same 标记。

## 2. 生成和评价的可复现条件

生成输入、模型权重和评价器必须作为一个合同保存。至少绑定：

- 750 task JSON SHA256、任务顺序、source/target ID、source SHA256。
- 目标噪声的生成方式和 seed。历史研究评价使用共享的 `EVAL_SEED=20261185`；部署验收使用任务 ID 派生的 deterministic epsilon 和 seed 42，二者不是逐位同一噪声协议。
- E/P 权重 SHA256、S10 解码器 SHA256、A0 encoder 与条件资产来源。
- E-only 或 E→A3→P 路径，E 的 `λ`、P 的 `s`、`tau0`、CFG 分支权重、solver、实际 P forward 调用数及解码方式。
- 原始输出 `meta.json`、逐任务 `eval.json`、结果 JSON SHA256、源码 freeze manifest 与环境版本。

历史 V35 `test750` 使用 S10，E draft 在缓存阶段转为 CPU FP16 后再载入。部署 pipeline 在线处理 E draft，不自动采用相同 FP16 缓存。因此只有任务、噪声、权重、solver、精度、preprocess 和 latent/RGB 比较都对齐，才可称为同协议复现。名义六个 solver 步在 midpoint 首步需要一次额外速度预测，部署计数为七个四分支 P batch 调用，即 28 次单条件等效 P 评价；加一次 E，共 29 个模型条件等效评价。报告这几个计数时注明是模型调用/条件等效计数，不写成 29 个 solver 时间步。

当前闭集任务曾参与模型旋钮、调度和部分工作点选择。它是锁定的研究评价协议，不能被描述为完全未触碰的 blind test。独立 V34 Holdout 有自己的任务缓存和参考图定义，也不能把其指标与 `test750` 逐点合并。One-shot 的 Core-5 / reference holdout 与山水 450-task 子风格测试同样独立报告。

## 3. 当前正式生产门控

正式发布权重仍是 V35 Final E/P 与 S10B。加速部署快照 `runs/deploy_3060/package/` 固定 `compile_ps`，在 RTX 3060 12GB WSL2 上完成 E λ=.75 和 E→P s=.72 两套全新 750 任务生成。与同运行/源码合同的 S3 accepted baseline 做 source-clustered paired bootstrap，150 个 source cluster、2000 次重复。门限为 DINO-C 与 DINO-S 95% CI 下界不小于 `−0.005`，Cross600 与 Same150 CSD Top-1 下界不小于 `−2` pp，LPIPS 差值上界不超过 `+0.005`。两条路径五项检查都通过。逐项值和生成收据见[部署验收报告](../system/optimization/3060_DEPLOYMENT_RESULT.md)及发布包 `evidence/acceptance.json`。

这是固定路径和强度的非劣验收。它没有证明所有 λ/s、四步 solver、其他卡型、全编译或 CUDA Graph 质量等价。最近的 4/5/6-step 与 K-bank 实验是独立的固定 checkpoint 候选结果，细节见[部署简化实验](../system/optimization/3060_SIMPLIFICATION_RESULTS.md)。

## 4. R6.1 研究候选的范围

R6.1 的配置在 [`configs/training/r6_1_zero_copy.json`](../../configs/training/r6_1_zero_copy.json)，摘要和数值见[`R6.1结果`](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)及逐任务来源 JSON。矩阵用 seed 42、闭集 `test750`、S10 解码；P baseline 为 3500 updates、effective batch 256 / microbatch 128、EMA 0.996；E baseline 为 2800 updates、effective batch 96 / microbatch 32、EMA 0.994。完整 matrix 并非每个输出 checkpoint 都以同等数量完成 full750。报告明确列出缺失曲线点评估、protocol mismatch 和 single-seed 证据限制。

因此，R6.1 是训练损失、microbatch、EMA 和长度方向的**候选研究证据**，不是通过当前部署门的替代生产权重。R6.3 Online/EMA early-stop 文档是待测实验计划。回顾式已观测子集 minimax 最优步数不能写成 online early stop。

## 5. 重跑评价的入口

先复核参考权重、缓存与数据路径，然后在有合适计算资源的隔离环境评价。只评价已有输出、不生成图像时，使用：

```powershell
python -m src.eval.measure --raw runs/<run>/raw/<arm> --out runs/<run>/measured/<arm> --device cuda
# PNG manifest 目录同样可用；meta.json 的 png_dir 相对该目录解析。
python -m src.eval.measure --raw runs/<run>/png/<arm> --out runs/<run>/measured/<arm> --device cuda --micro-batch 32
```

消融证据审计与后续训练/推理实验优先级见 [CLEAVE 消融审计](../ablation/conclusions.md)。

可以改用 `--device cpu` 做裁判推理，前提是机器内存和运行时间允许。`--no-png` 禁止另存 PNG；`--limit N` 是抽样诊断，不能通过完整评价门。运行前需确保评测特征依赖均能从本地 cache 离线载入。

生产部署的 750 任务评价并非调用上面的 standalone R6 runner。它由 [`deploy.optimize`](../../deploy/optimize.py) 的 `--stage full` 执行冻结 `compile_ps` 发布环境的生成、测量与 paired gate。该入口会使用 CUDA 并生成完整 750 任务。它是需要资源和已就绪 release 输入的完整作业入口，本次文档资产审计没有启动它。

R6.1 密集曲线只接受冻结的 evaluator/config/source hash 和指定 checkpoint。计划展开无需加载模型：

```powershell
python -m src.train.evaluate_checkpoints --config configs/training/r6_1_checkpoint_curve.json --plan-only
```

`--check-inputs` 会只读检查每个 checkpoint、复用评测、冻结源码和所需资产。若任何输入缺失，脚本拒绝开始曲线；计划输出不构成复评结果。

## 6. 机器证据的最低要求

每一条正式质量结果至少保留：

```text
run/
  config/input.json
  config/effective.json
  recipe.json or deployment manifest
  raw/<arm>/meta.json + raw batches or PNG receipts
  measured/<arm>/eval.json
  measured/<arm>/summary_arm.json
  source/checkpoint/decoder/task/reference SHA256
```

完整报告、固定源任务和 source-cluster paired bootstrap 应由已有 `src.eval.runner`、`src.eval.metrics` 或部署 freeze gate 实现。只报告平均 PNG、smoke 或局部子集，不能标记为通过完整 test750 验收。
