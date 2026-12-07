# 数据流与张量契约

## 输入到公共 latent

推理输入为 `B×3×512×512` RGB，值域 `[0,1]`。A0 编码前变换到 `[-1,1]`，对 encoder posterior 取均值，再乘 `0.18215`，得到 `z_s: B×4×64×64`。生产 S10 输入保持缩放 latent，由 `decode_s10` 在内部恢复比例并且恰好调用一次 checkpoint 自带的 `post_quant_conv`。

源图灰度支路送入冻结 ImageNet ConvNeXt-Tiny Stage 3，计算出 `Q32: B×32×16×16`；4×4 场景 key 路由出目标派 K8 的 417 维条件。结构先验还包括 E 使用的 C64，以及 P 使用的 Y16。Q32 是约束二阶聚合通道相关的空间条件，不等于无风格的纯内容表征。

## E-Core 编辑

E 接收 scaled latent、C64、Q32、目标标签、编辑强度 `λ` 与显式随机噪声，输出 `z_E: B×4×64×64`。当服务请求走高内容路径时，`z_E` 直接送入 S10B。该路径只调用 E 一次，不加载或调用 P。

`λ` 是 E 编辑旋钮。E 输入噪声通过网络输入项参与计算，不应与 P 的轨迹起点混为一谈。

## A3 与 P-Core 重绘

强重绘路径先以训练集按目标派估计的亮度/色度矩对 `z_E` 做 A3，得到解析起点 `z_A3`。A3 无可学习参数。P 用噪声 `ε` 构造

`z_tau0 = (1 - tau0) ε + tau0 z_A3`。

P 每个阶段在 `z_t: B×4×64×64` 上预测速度，条件包括时间、目标标签、417-D 全局风格、`Q32`、`Y16`、layout scale 和 gamma。`Q32/Y16` 只在 16×16 瓶颈注入；P 不接 E 的 64×64/32×32源图跳连。求解器最后将 latent 交给 S10B。

重绘旋钮 `s`、E 的 draft `λ`、轨迹起点 `tau0` 和离散积分步数是不同量。现役发布配置使用六个名义步，midpoint 首步会额外调用一次 P 主干，所以共有七次四分支 batched P 调用。每次四分支一次 4B 前向，按单条件模型评价数计算，共 28 次 P 评价，再加 E 的一次评价，总 29 NFE。部署 runtime 和 runtime hook 才是实际调用数的验证来源。

## 评价侧数据

闭集 `test750` 有 600 个 Cross 与 150 个 Same 任务。报告应分别给 Cross600 和 Same150，并明确是否另报 All750。对照候选需绑定相同 source、target、noise、权重、任务序列及解码器。One-shot、独立 Holdout、山水任务和闭集测试使用不同协议，不合并成一个排行榜。

主要依据是 [Final 系统复现合同](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)、[3060 部署验收](../system/optimization/3060_DEPLOYMENT_RESULT.md)与[评价协议索引](../exp/EVALUATION_PROTOCOL.md)。
