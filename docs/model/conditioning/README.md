# 公共条件模块：Q32、417-D 与 K8

## 内容布局 Q32

当前空间条件由灰度 ConvNeXt-Tiny Stage-3 特征经训练集拟合的 32 维基投影，再作逐图 Stiefel 极分解形成 `32×16×16` 表示。它使空间聚合的通道 Gram 接近固定正交结构，减少由二阶相关泄漏的源风格；空间位置仍能预测部分风格，不能把它描述成彻底去风格的内容编码。

代码里的局部旧名称 `dino_proj` 不表示生产 Q32 来自 DINOv2。历史 core 选择和部分教师资产仍具有 DINO 血缘，见[系统复现说明](../../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。

## 全局目标描述与原型路由

目标描述 417-D 拼接 Oklab 统计 27-D、Haar 能量 6-D 与 RGB ConvNeXt Stage-3 全局均值 384-D。P-Core 使用全训练集统计归一化，E-Core checkpoint 另存其自身 `raw_stats`，不可交叉替换。

K8 是每个闭集目标派的八个离散子派原型。推理用源图 4×4 场景 key 匹配目标派 bank。历史比较不支持将连续 417-D 直接混合普遍优于 K8。

实现见 [`src/model/conditioning.py`](../../../src/model/conditioning.py)、[`exp/v32_nodino/cnx_layout.py`](../../../exp/v32_nodino/cnx_layout.py)与[`src/train/core/p_conditions.py`](../../../src/train/core/p_conditions.py)。具体投影、归一化及资产血缘以 [Final 系统章](../../performance-final/03_SYSTEM_AND_REPRODUCTION.md)为权威。
