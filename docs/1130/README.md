# V35 训练入口

> 2026-12-01整理的入口说明快照，描述2026-11-30起的本地接口。其依赖`train.py`、`src/train/`与`configs/training/`在本工作区可用，代码整合与本次文档提交分开进行；文档存在不表示新克隆已经具备该入口，也不表示训练已运行。正式调用前须核对已提交代码、配置和运行manifest。

V35 现役 E/P 训练入口统一为仓库根 `train.py`，训练超参数由 JSON 管理：

- P-Core：`python train.py --config configs/training/p_core_v35.json --check`
- E-Core：`python train.py --config configs/training/e_core_v35.json --check`
- 两核顺序训练：复制任一配置，将 `cores` 设为 `["E", "P"]`，再设一个新的 `run_name`。

`--check` 检查当前配置真正需要的资产、数据池字段和 trainer 函数签名；去掉它才会执行训练。P 默认从随机 step 0 初始化，E 使用原始初始化流程。C2 checkpoint 是已训练的最终基线，不是此 scratch 训练入口的初始化权重。R4 continuation 不在本入口调用链内。

SWD 关闭消融直接运行 `python train.py --config configs/training/p_core_v35_swd_off.json`。JSON 的 `p.disable_s10_swd` 必须是布尔值；关闭时训练不构建 S10/VGG/ConvNeXt SWD critic。正式 test750 评测仍需要 S10 解码器。

细节见 [V35 训练架构和参数映射](ARCHITECTURE.md) 与 [本次改动、测试和 Git 记录](MIGRATION.md)。
