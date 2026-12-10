# 工程实现、性能与部署

本目录区分训练性能、模型执行优化与部署交付。报告运行吞吐、端到端时延、显存和质量门时必须标注 GPU、batch、精度、缓存和计时边界。

- [项目整理、清理与收束](PROJECT_CLOSURE.md)：权威入口、旧协议状态、3060实际清理回执和未完成项。
- [训练 Infra](TRAINING_INFRA.md)：训练输入数据、编译、优化器和启动设施。
- [3060部署结果](../system/optimization/3060_DEPLOYMENT_RESULT.md)：冻结发布包、端到端实测、质量门及分段profile。
- [运行与重测](../reproduction/EVALUATION.md)：发布包命令、任务/随机种子合同和完整Test750评测流程。
- [3060 实测与质量门](../system/optimization/RESULTS.md)：经过逐任务验收的工具执行方式与未采纳候选。
- [最新 R6.1 成本核算](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)：以训练器耗时与阶段墙钟分列，不推断没有硬件计数器支持的瓶颈。

## 工程结果边界

原 V35 固定质量路径仍是生产权重。3060 `compile_ps` 及 A0 TRT 的实际采用范围以逐档 Test750 门控报告为准。Fast-5 尚有 Same150 区间不确定档，Full TRT、编码器剪枝和全谱单分支 CFG 学生各自保留为未采用或不完整研究。

R6.1 configuration 启用 BF16、fused AdamW 与模型编译，训练有效 batch 为 P=256、E=96。一个 micro256/128 对照在固定有效 batch 下 throughput +0.31%，峰值分配显存 +10.06GiB。现有日志不含完整任务 H2D/D2H trace 或 GPU kernel profiling，因此不把 `r6_zero_copy` 标志描述为实测无搬运，也不将配置具备的编译功能写作已证明独立加速。

E 与 P 的实际预算和损失公式以[最佳配方](../exp/BEST_RECIPES.md)及各 Final 组件长文为准。当前训练资产清单与复训限制以[复现首页](../reproduction/README.md)为准。
