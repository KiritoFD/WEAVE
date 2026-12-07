# 训练基础设施与计时口径

## 入口与配置

当前统一入口解析 JSON 到 `TrainingRequest`、`PCoreConfig`、`ECoreConfig` dataclass，并拒绝未知字段。命令为：

```powershell
python train.py --config configs/training/e_core_v35.json
python train.py --config configs/training/p_core_v35.json
```

这两个配置为当前代码接口示例，不保证重建论文历史运行所需的隐藏 cache、历史源码 snapshot 或随机状态。正式生产训练数值及严格资产清单见[最佳配方](../exp/BEST_RECIPES.md)。

## 精度与优化

R6.1 JSON 显式设置 BF16、fused AdamW、模型级 compile、关闭 CUDA Graph，并通过固定 seed 初始化多个 EMA 轨迹。配置字段存在不等于每个优化项都经独立 profile 证明有速度增益。R6.1 运行报告中也明确说明缺少完整 H2D/D2H trace 和 GPU counter，不能声称整个训练为零数据搬运或量化其归因收益。

生产部署的 channels-last 约定只对实际已测模块生效。训练中批大小、有效 batch、microbatch 和损失分母都会影响结果。P 的 R6.1 microbatch 改变还改变 Y16 归一化选择时，不能称纯吞吐调优。

## 训练时间

报告至少区分 optimizer 训练时间和阶段墙钟。V35 Final P C2 原始报告为 44.34 分钟、峰值显存 7.248 GiB；另一次消融重训约 41.5 分钟、峰值约 18.95 GiB。它们是不同运行，不能合并成同一测量。R6.1 P111 为训练器时间 38.99 分钟、阶段墙钟 52.83 分钟。

## 检查点与恢复

最终 EMA checkpoint 不是可恢复训练状态。只有同时持久化 online、EMA、optimizer、scheduler、RNG、采样器游标、step、源码/config/资产指纹的 resume 才支持完整续跑。具体历史缺失详见[生产配方和资产表](../exp/BEST_RECIPES.md)。
