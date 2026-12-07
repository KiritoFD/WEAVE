# S10B：剪枝 latent 解码器

## 输入输出合同

仓库保存和传递的是 scaled latent。解码必须使用 `src.utils.decode_s10`，由它除以 scaling factor 并通过 checkpoint 内的 `post_quant_conv` 恰好一次，再经 StudentDecoder 得到 RGB01。不要将 scaled latent 直接送进原 SD-VAE decode，也不要重复应用 PQC。

生产权重为 `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt`。S10B standalone 发行包与旧 S10 权重兼容性依照正式资产文档核对。训练、Taylor 结构剪枝、恢复目标和质量取舍的唯一权威说明见 [S10 训练报告](../../performance-final/04_EVIDENCE_AND_TUNING.md)及[资产合同](../../performance-final/03_SYSTEM_AND_REPRODUCTION.md)。

## 证据范围

Decoder pruning 从 49.49M 减至约 10.66M 参数。既有相同 latent 对照显示目标 Top-1 与 LPIPS 有改善，DINO-C/S 有小幅代价，因此应报告指标与协议，不能称为每项质量全面胜出。训练历史主要为剪枝加 L1/LPIPS 恢复，不是教师蒸馏。

结构层加载器与解码 helper 位于 [`src/utils/vae.py`](../../../src/utils/vae.py)。部署实际输出使用 S10，固定小工具不能绕过 decode helper。
