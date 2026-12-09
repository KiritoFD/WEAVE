# S10B 紧凑解码器与频谱响应

## 问题与方法

完整 SD-VAE decoder 面向自然图像重建。艺术编辑的最终 latent 已带有生成纹理，解码器可能进一步改写其频谱。S10 通过 Taylor 通道重要性剪枝将 decoder 从约 49.49M 参数缩至约 10.66M，再使用真实训练图像的 512px L1 与 LPIPS 监督恢复输出能力。S10B 是包含 `post_quant_conv` 的自包含打包形式，与闭集系统使用的 S10 权重相同。

## 固定 latent 实证

P9b 对同一缓存 latent 更换解码器，不重新运行生成器。S10B 相比冻结原 SD-VAE，在 P s=.85、1.00、1.50 的目标 Top-1 分别提高 7.33、12.17、8.33 个百分点；s=1.00 配对区间为 [+9.33,+15.17]。E+A3 高内容点提高 9.17 个百分点。独立 decoder 计时来自较早的 P2 解码器实验，约从 74.84ms 降为 21.82ms，约 3.43 倍。固定 latent 隔离了下游 latent 质量变化对 P9b 对照的影响，但不能说明它对所有图像指标占优。部分工作点的 DINO-C 下降，传统重建指标也有代价。

Haar-HH 观测中 S10B 相对原 decoder 低约 45–58%，WikiArt fine-tuning 对照约低 73%。这些数值与频谱解释相符，但还没有隔离“HH 能量本身就是源纹理”、特定 Taylor 剪枝通道导致风格收益或自然图像先验是唯一原因。decoder 替换同时改变所有层的响应，不能凭整体消融识别某一频带的中介因果。

## 适用与接口

S10B 被采用为当前研究评测/出图统一 decoder。项目 scaled latent 应通过 `src.utils.decode_s10`，该入口负责除以 0.18215 并恰好一次应用 checkpoint 内 `post_quant_conv`。重建结果显示 L1/LPIPS 相比原 decoder 略差，S10 不是无损压缩或所有指标支配。训练轨迹、数据清理、独立测试和 full SD-VAE 对照见[系统与复现合同](../system/final/03_SYSTEM_AND_REPRODUCTION.md)、[S10 原报告](../archive/cleanup_20261118/docs/v6/S10_FINAL_REPORT.md)及[论文固定 latent 审计](../archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/01_EVIDENCE_LEDGER.md)。

独立重建口径中，S10 的 L1/PSNR/SSIM/LPIPS 较原decoder略差，而固定CLEAVE latent的P9b目标Top-1在若干端点提高。Haar-HH观察为原decoder .0125、WikiArt fine-tune .0037、S10B .0070；它与“纹理响应改变”的解释相容，但没有随机化单一频带。S10剪枝+真实图L1/LPIPS恢复同时改变整网，现有对照不识别Taylor选通道或某频带为因果中介。重建误差与生成latent的目标识别必须作为两个评价问题分开陈述。
