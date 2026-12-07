# 推理优化与运行计数

质量协议固定为 E 路径或 E→A3→P 路径、S10 解码、目标标签、强度、初态噪声及 solver schedule。默认已验收的部署编译配置是只编译 P-Core 与 S10 的 `deploy/configs/compile_ps.json`。它维持 FP16、Midpoint 启动、六个名义 P 步、四分支 CFG。四个名义步另有独立质量结果，但不替代发布默认六步。

Midpoint startup 的第一步需要预测中点速度，然后在同一名义区间完成校正。因此六个名义步实测为 7 次 P 批量四分支模型调用、28 次单条件等效评价；加 E 一次，总 29 NFE。调用数来自 [`exp/deploy_v35/pipeline.py`](../../exp/deploy_v35/pipeline.py) 的实际模型计数器，名义 steps 本身不能直接当 NFE。

3060 compile_ps 在相同 S3 生产基线下，E λ=.75、P s=.72 均完成 750 任务门控；常驻时 RGB→RGB wall P50 分别为 B1 112.44 ms、227.83 ms，B4 108.44 ms、211.82 ms。对应加速为 1.51×、1.57×（基线分别 169.72、357.08 ms）。首次编译不包含在稳态计时，单图 CLI 每次进程重启都会支付初始化成本。详见[部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md)。

全编译、CUDA Graph 与其他推理旋钮属于候选，需绑定冻结模型和完整 Test750 配对门控再升级。
