# V35 JSON 训练入口与代码组织迁移

根目录 `train.py` 统一分发 E/P 训练配置；`src/train/` 提供 typed JSON schema、矩阵展开、资产与 trainer 预检、配置 provenance、训练/评测分发和运行状态。配置位于 `configs/training/`。标准命令为 `python train.py --config <json>`，`--json` 为兼容别名；`--check` 只校验，不启动训练。

E/P 活跃模型实现位于 `src/model/`，训练核心位于 `src/train/core/`；`exp/` 训练入口保留为历史兼容与实验入口。旧的 `src/model/` 平铺文件改为 shim，避免破坏现存 import。部署 evaluator 位于 `deploy/training/`，可在没有训练端依赖的独立进程中校验完整 test750 结果并复用已有输出。

R6.1 continues the same entrypoint and factors P's update/model helpers and E's test750 evaluation into role-specific `training/`, `inference/`, and `evaluation/` modules; `exp/v34_frontier/` imports the moved P helpers directly. The R6.1 matrix contract and measured smoke status are maintained in [CLEAVE R6.1](../CLEAVE_R6.1_4090_ZERO_COPY_TRAINING.md).

## 配置和运行合同

- `configs/training/p_core_v35.json`、`e_core_v35.json` 定义单核心训练参数；`r5_matrix.json` 与独立消融配置通过 `extends` 展开每个独立臂。未知参数、错误类型及无效组合在 GPU 更新前失败。
- scratch run 记录输入和解析后配置、资产与源码 provenance、step0 初始化合同、resume、EMA 与 RNG 状态。矩阵臂使用独立的 run directory 和锁；运行中不得覆盖远端源码、JSON 或 manifest。
- R5 固定 seed42 scratch、test750、Same150 无 bypass 和 S10。关闭 E/P Patch-SWD 不等于关闭全部 E 图像损失；当前 R5 目标与开关见 [R5 JSON 矩阵](../system/optimization/training/R5_JSON.md)。实际启用臂和结果必须以远端每臂 manifest、checkpoint 与 `eval.json` 为准。
- 训练进程与部署 evaluator 分开，报告保留 task-level rows、Cross600/Same150 计数及裁判输出。训练后评测耗时单独记账。

## 核验

本次代码交付按根目录新入口配置和训练实现组织。提交前运行 R5 JSON / switch / core 测试及文档链接检查；运行期间的性能结论以具备源码 provenance 的远端状态和定点速度审计为准。当前 R5 4090 实测开销与尚未部署的性能候选见[训练速度与开销审计](../system/optimization/training/R5_TRAINING_COST.md)。
