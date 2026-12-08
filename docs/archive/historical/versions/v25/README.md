# V25 历史审计数据

本目录仅保存既有消费者仍引用的历史机器结果，不代表当前部署模型。`audits/a04_strength_curves.json` 生成于2026-11-19，记录19个V25实测臂的强度映射、斜率和Pareto信息；原任务与输入路径保留在JSON内。

`src/v25/config.py` 与 `tools/v25_cpu/a07_cost_model.py` 使用该相对路径，所以本次不机械搬动文件。当前V35/3060结果从[性能入口](../performance/README.md)读取，不能把V25比例或速度替代现役部署实测。
