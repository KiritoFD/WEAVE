# 潜变量频谱与 Decoder 响应

## 已观测到的结果

固定缓存 latent 后替换解码器，可以测量解码模块如何改变同一生成器输出。S10B 有更少参数、更快独立解码与较高的若干目标画派 Top-1；与此同时部分 DINO-C、LPIPS/重建指标有代价。不同 VAE 频谱的 Haar-HH 读数与艺术纹理解释方向一致，WikiArt fine-tune 版的高频衰减更大且目标指标不占优。

该证据说明 decoder 并非被动的逆映射，解码响应会改变生成图的下游评测结果。它不识别高频读数的因果中介，也不意味着自然图像 decoder 在全部分布上有害。S10 剪枝与真实图恢复是一个联合改动，固定 latent 对照没有将 Taylor 通道选择、训练目标、分辨率与频带分别随机化。

## 重建与下游质量不可互换

在独立重建测试上，S10 的 L1、PSNR、SSIM、LPIPS 较原 decoder 略差，目标画派保持分类也低于原 decoder。后续 CLEAVE 生成 latent 对照又观察到 S10B 在若干强风格点的目标分类收益。这两类结果分别回答重建和生成响应问题，不能按一个指标统一排序。S10 最终作为统一研究解码协议是一项有明确应用范围的选择，同时带有报告过的重建代价。

来源与接口详见[S10B 方法页](../method/SPECTRAL_DECODER.md)、[原 S10 报告](../archive/cleanup_20261118/docs/v6/S10_FINAL_REPORT.md)和[系统接口合同](../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。
