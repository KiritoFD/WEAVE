# 理论解释与经验边界

本目录分开记录数学不变量、由实验证据支持的解释和未验证假设。图像指标是模型行为观察，不能自动升级为机制定理。

- [源风格泄漏与 Stiefel 过滤](SOURCE_STYLE_LEAKAGE.md)说明 Gram 归一化的准确数学范围，以及 Q32 留存的信号。
- [后验源锁定机制](POSTERIOR_SOURCE_LOCK.md)澄清 Flow Matching 最优场、条件标签 dropout 与源锁实验之间的关系。
- [内容—风格—识别率取舍](CONTENT_STYLE_TRADEOFF.md)解释综合分与任务识别率为何可能背离。
- [潜空间频谱和解码响应](LATENT_SPECTRAL_PROPERTIES.md)归纳 S10B 结果，标明仍缺的频带因果证据。
- [训练动力学与早停](TRAINING_DYNAMICS.md)总结 R6.1 已观测曲线、EMA 与候选停止器的验证要求。

方法实现见[方法说明](../method/README.md)，逐实验证据见[统一台账](../exp/EXPERIMENT_LEDGER.md)。
