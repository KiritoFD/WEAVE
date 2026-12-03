# V35 JSON 训练入口

仓库根 `train.py` 统一加载 `configs/training/*.json`，并通过 `src/train/` 校验 typed 配置、资产和 trainer contract。检查配置运行 `python train.py --config <json> --check`；正式执行时移除 `--check`。`--json` 是兼容别名。

V35 现役 E/P 训练入口统一为仓库根 `train.py`，训练超参数由 JSON 管理：

- P-Core：`python train.py --config configs/training/p_core_v35.json --check`
- E-Core：`python train.py --config configs/training/e_core_v35.json --check`
- 两核顺序训练：复制任一配置，将 `cores` 设为 `["E", "P"]`，再设一个新的 `run_name`。

`--check` 检查当前配置真正需要的资产、数据池字段和 trainer 函数签名；去掉它才会执行训练。P 默认从随机 step 0 初始化，E 使用原始初始化流程。C2 checkpoint 是已训练的最终基线，不是此 scratch 训练入口的初始化权重。R4 continuation 不在本入口调用链内。

SWD-off、独立消融和 scratch 矩阵入口见 `configs/training/` 与 [R5 JSON 矩阵](../system/optimization/training/R5_JSON.md)。开关范围按对应训练核的 schema 解释；E 的 Patch-SWD-off 不等于关闭矩匹配、结构项或判别器。

调用链和代码组织见 [V35 训练架构和参数映射](ARCHITECTURE.md) 与[代码迁移说明](MIGRATION.md)；4090 的运行时长、训练瓶颈和待验证性能项见[训练速度审计](../system/optimization/training/R5_TRAINING_COST.md)。

2026-12-03 R6.1 实验结果与早停 CPU 审计见[完整矩阵和部分 checkpoint 曲线报告](../CLEAVE_R6.1_RESULTS_20261203.md)及[早停证据 / 后续验证计划](../CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md)；具体 18-arm 训练入口、numbered EMA 推理存档和 profile 环境选项在 [ARCHITECTURE.md](ARCHITECTURE.md) 的 R6.1 章节。
