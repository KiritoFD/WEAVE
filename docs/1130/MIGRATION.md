# V35 JSON 训练入口

> 历史实现记录：2026-11-30本地接口迁移，2026-12-01仅整理文档。下文记录当时的实现合同，不替代后续JSON配置和运行manifest；源码是否进入当前提交须按[入口说明](README.md)核对。

仓库根 `train.py` 是 E/P 的统一调用入口，配置格式为严格校验的 JSON：

```powershell
python train.py --config configs/training/p_core_v35.json --check
python train.py --config configs/training/p_core_v35.json
python train.py --config configs/training/p_core_v35_swd_off.json
python train.py --config configs/training/e_core_v35.json --check
```

P 配置只暴露更新数、优化器日程、batch/micro、checkpoint 间隔和 `disable_s10_swd` 开关；SWD-off 示例与默认训练 JSON 使用完全相同的其他配方。P 从随机 step 0 初始化。E 沿用既有初始化与原训练目标。可被 JSON 指定的资产仅限实际传入 trainer/evaluator 的 Pool C、S10、评测 E checkpoint 和 SWD critic 权重；训练器固定消费的项目缓存由入口按规范路径检查。

`--check` 不建 CUDA context、不训练；它检查配置类型、必需文件、池字段和 Python trainer 签名。训练运行将 input/effective JSON、资产清单、状态、checkpoint 和评测记录写入 `runs/training/<run_name>/`。每个 `run_name` 使用目录锁，避免覆盖或并发启动。

底层 P 函数的正式名称为 `train_pcore_v35`；历史 `train_pcore_v34` 名称保留为兼容别名。R4 参数映射和 R4 调度器不属于该入口。
