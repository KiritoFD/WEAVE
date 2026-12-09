# 理论解释与经验边界

# 理论解释与经验边界

此处只维护无法等同于实现或单个测量结果的数学假设。条件 Flow Matching 的Bayes最优场见[源锁理论](POSTERIOR_SOURCE_LOCK.md)；Stiefel极分解假设与Gram可辨性边界合并在[Q32算法页](../method/STIEFEL_QUOTIENT.md)。

评测指标的Q公式、Cross600/Same150聚合及不能代换的含义属于[评价协议](../exp/EVALUATION_PROTOCOL.md)；S10频谱观察见[S10B算法页](../method/SPECTRAL_DECODER.md)；R6.1损失、EMA和训练长度观察见[训练目标索引](../method/TRAINING_OBJECTIVES.md)。这些是协议绑定的经验，不是泛化定理。逐实验数值和来源指针见[唯一实验台账](../exp/EXPERIMENT_LEDGER.md)。

## 复合分数的解释边界

R6.1 使用 \(Q=-\log(\exp(-10C)+\exp(-15S))\)，其中先分别计算Cross600的平均DINO-C/DINO-S；CSD Top-1不进入Q。较小的尺度化C/S项对复合值影响更大，因此Q上升、Top-1下降可能同时发生。示例：R6.1 P2500相对P111在s=1 Top-1 +6pp、Q −.04499；s=1.5 Top-1 +13.17pp、Q −.28860。这是指定seed与工作点的度量行为，不证明Q等同人类偏好。精确指标口径以[评价协议](../exp/EVALUATION_PROTOCOL.md)及[R6.1原报告](../archive/historical/experiments/r6_1/CLEAVE_R6.1_RESULTS_20261203.md)为准；Same150是恒等控制，All750是任务加权汇总，不是新的泛化集。
