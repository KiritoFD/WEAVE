# E-Core：单步高内容编辑

## 作用

E-Core 直接预测源 latent 到目标强度结果的单步残差。外层结构在 `λ=0` 保持严格 identity，随 `λ` 增加降低源高频直通占比。高内容生产路径运行 E 一次后直接 S10B 解码。强重绘请求则把 E 作为 P 的草稿生成器。

## 结构与参数

生产 checkpoint 对应 `UnifiedHybridUNet`，64→32→16→32→64 U-Net，约 11.13M 可训练参数。灰度 ConvNeXt Stiefel Q32 在瓶颈注入，C64 结构特征进入 E 的空间路由。实现及训练损失细节以 [Final E-Core 说明](../../performance-final/01_E_CORE.md)为权威。

## 监督边界

正式 V32/V35 E 以 latent Huber、一级 Haar 高频项、冻结 S10 的 pixel/style bridge、Moment、VGG 与 ConvNeXt/RGB Patch-SWD、GSS、LCN 和渐入式 GAN 组成完整目标。每次更新的 S10 像素分支只覆盖四个 cross 样本；这不是整批解码监督。Patch-SWD 仅在 R6.1 E 候选矩阵中关闭，不能据此改写 Production E 的训练配方。V32 E 当前结果也不是 R6.1 新训练臂的结果；Moments/GSS/GAN 因子消融按对应 run 报告。

V32 teacher 的历史训练血缘包含 V22 路径。当前 student active forward 不依赖 DINO 特征不能改写成全链路 DINO-free。

## 状态

- **Production**：V35 Final E checkpoint，11,131,268 参数，2,800 updates，EMA 0.994；按部署验收使用 λ=.75。
- **Best observed**：R6.1 的 EMA/损失臂是在 seed42、闭集开发协议上的候选，不自动替换生产 E。不同目标偏好不同：E101 的 Top-1 较高但 Q 低于 E111；E001 的 Q 较高而 Top-1 较低。
- **Recommended next**：保留 V35 E 作为正式工作点。先用独立数据/seed 与完整质量门审查 R6.1 的候选，再确定是否值得更换训练监督。

复现条件与训练资产见[最佳配方](../../exp/BEST_RECIPES.md)及[系统资产说明](../../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。
