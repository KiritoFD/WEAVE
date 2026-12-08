# 训练动力学、EMA 与早停

## 训练步数不是质量单调轴

R6.1 在单一训练 seed 的矩阵里改变损失组成、P 的 Y16 归一化、学习率和完整训练周期。损失开关改变质量目标与成本；R6.1 E 臂关闭 Patch-SWD，是区别于 Production E 配方的候选，不得反写成 Production 设置。E 的 GAN-only 在指定 EMA/工作点取得略高 Q，但 Top-1 低于三项组合；P microbatch-local Y16 分母在 s=1 取得最高 Q，却在不同强度下不一致；2500 步 P 令某些强风格 Top-1 上升，同时 Q 和内容相关指标下降。损失或步数的“优胜”都依赖部署工作点与效用指标。

密集 P111 是一条 seed42 训练轨迹且存在未完成评测。不同强度的 Q 峰在 2,800 与 3,200 步，已测 Top-1 峰在 1,900 步。25 个公共检查点上的回看 oracle 挑 2,800 步只表示该不完整轨迹的事后子集结果。不能把它当作在线可用规则、完整轨迹最优或跨 seed 结论。

## EMA 与 Online

EMA 是一组由过去 online 更新平滑得到的参数，并不等于当前 online 权重。不同 decay 会在更新历史上使用不同时间核。R6.1 记录固定 decay 与 ramp 结果，但主动力学曲线固定使用 EMA .996，并没有对所有 step 做完整的 online/EMA 成对测量。不要把 EMA 曲线解释成 online 动态，也不能由每百步编号 EMA 反推历史逐步梯度。

## 三种不同的早停主张

需要分别验证训练状态量是否变化、该量在控制已知 step/LR 后能否预测未来质量，以及按信号停止在独立轨迹上是否节省净成本并维持质量。R6.1 的内部量只有稀疏记录。CPU 小探针与正式 GPU 评测的草稿、噪声起点及 CFG 参数不同，不是同协议预测检验。历史 oriented-HF rule 的日志重放来自结构不同的共享干线 LL/HF 模型，它不构成当前 CLEAVE P 的部署早停器，更没有证明在线停止时省下的更新数。

有因果和外部效度的停止器需要多个训练 seed、独立源级保留集、预注册返回权重/质量容差、仅用训练前缀构造信号，并把探针耗时计入净节省。参考 [R6.1 早停计划与证据](../archive/historical/experiments/r6_1/CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md)、[机读动力学分析](../performance/data/r6_1_early_stop_analysis_20261203.json)和[训练动力学结果](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)。
