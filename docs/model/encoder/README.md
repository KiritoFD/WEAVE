# A0：艺术微调 VAE 编码器

A0 将输入 RGB01 变换为 `[-1,1]` 后经冻结 VAE encoder 和 `quant_conv`。使用 posterior mean，乘 SD1.5 `0.18215` scaling factor，输出 `B×4×64×64` scaled latent。当前生产系统使用艺术微调 A0，不等同于官方 SD0 encoder。

编码活跃参数为 34,163,664。生产资产位于 `runs/a0/a0_encoder_only.pt`。模型加载及版本、数据血缘应按本地资产 manifest 核对。端到端系统说明记录了该路径在当前工作树中的实际状态与限制，见[系统复现说明](../../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。实现见 [`src/utils/vae.py`](../../../src/utils/vae.py)。

A0 冻结后由 RGB encoder 在推理执行。V35 Final E/P 训练消费的是已编码 latent/cache，不能把线上 A0 前向描述为 E/P 每一步的一部分训练成本。
