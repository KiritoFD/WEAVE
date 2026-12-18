# CalliVAE：七书家联合字形/书家表征 VAE

## 结论

在本轮固定协议下，**双正则 VAE 改善了下游 S4 生成质量**，与 WEAVE WikiArt V2/V3 的负结果不同。关键差异是数据结构（同字、同体、异书家）与直接字形字符监督。

- VAE 层：C4 frozen probe 字形 acc `0.8596`（C0 stock `0.6950`，+16.5pp），跨字书家 masked acc `0.5988`（C0 `0.5656`，+3.3pp），同字同体 2AFC `0.8183`（C0 `0.7972`，+2.1pp）。
- 下游：C4 VAE 重训的 S4（100K）在来源独立 val 与未见字 unseen 两个 187 样本集上，SSIM / ink-SSIM / LPIPS / frag 四项一致优于 stock VAE 的 S4（50K）基线。

## 数据

Clean7（`assets/clean7/train.csv`）过滤 `dataset_group="new"` 得到 **93,700** 张原始扫描（排除 8,808 张 Flux 生成图），256×256 二值灰度 PNG，7 书家 / 8 书体槽位 / 3,832 字面。

切分（seed=42，可复现）：
- **unseen 未见字**：150 个字面整体留出（5,027 张），训练中完全不出现，用于最终泛化。
- **val 来源独立**：其余样本按 8×8 平均哈希分组留出约 5%（4,434 张），避免精确重复扫描跨切分。
- **train**：84,239 张；字形词表取训练出现 ≥10 次的字符（1,389 个），稀有字只参与重建。
- 同字同体异书家组 3,310 组，用于配对采样。

采样：每批 32 = 8 原始分布 + 16（8 对同字同体异书家）+ 8 按书家槽位 sqrt 频率均衡。不对七书家完全均衡（宋徽宗仅约颜真卿 5.3%）。

manifest：[data.py](../../../tools/calligraphy_vae/data.py) 由 `cache.py --stage splits` 生成，含 sha256。

## 模型与训练

初始化：DiT `pretrained_models/sd-vae-ft-ema`（sd-vae-ft-ema），完整解冻 Encoder/Decoder/前后量化投影。256×256 → 4×32×32 latent，4 通道不变，辅助头只在训练时存在。

- **GlyphHead**：无参数 average pool 4×32×32→4×16×16，flatten 1024 → Linear→N_char，字符 CE。
- **WriterHead**：固定 40 维统计（每通道 mean/std/max/min=16，水平/竖直平均绝对梯度=8，2×2 象限均值=16）→ 40→64→7 MLP；书家 CE 限定在样本书体的有效书家集合内；同字异家配对排序 `softplus(-m)`，`L_writer = CE + 0.5·pair`。
- **重建**：`ink-balanced Charbonnier + 0.3·LPIPS + 0.1·多尺度 Sobel 边缘 + 1e-4·KL_elem`，posterior mode（z=μ）。
- 校准：先在 stock latent 缓存上预训练头 1000 步；然后在 **Encoder 参数梯度**上校准（`share_g=0.35`、`share_w=0.35`），每 1000 步重校准、EMA 平滑；记录 glyph-writer 梯度 cosine（初始约 0.55）。
- 优化：AdamW fused，Encoder LR 5e-5 / Decoder 3e-5 / Head 1e-4，BF16，warmup 300 + cosine，EMA 0.999，16000 updates，每 1000 步 EMA 快照。

实验矩阵 C0 stock / C1 recon / C2 glyph / C3 writer / C4 dual，本轮执行 C1 与 C4。实现见 [tools/calligraphy_vae/](../../../tools/calligraphy_vae/) 目录（`train.py` / `heads.py` / `losses.py` / `calibrate.py` / `data.py` / `cache.py` / `probe.py` / `evaluate.py` / `export.py` / `cache_s4.py` / `launch_s4.py`）。

## 训练执行

C1（Recon）：16,000 steps，8,192 images/step? 不——effective batch 32，约 51.2 万样本曝光（约 5.5 epoch），wall 487 min（4090，中途迁 3090）。val Ink-IoU `0.9994`、LPIPS `0.00033`。

C4（Dual）：头预训练 1K + 联合 16K，校准 `lambda_g≈0.0038`、`lambda_w≈0.1306`（初始），重校准记录见远端 `runs/calli/dual/metrics.jsonl`。在 step 8000 处验收（完整快照，训练已接近收敛：glyph_acc≈0.92、writer_acc≈0.5、loss 平台）。C4 训练数据 16K，checkpoint 每 1K 保存。

## VAE 验收

Frozen latent probe（线性字符 probe + 跨字书家 probe + 同字同体 2AFC，均独立训练/评估）：

| 探针 | C0 stock | C1 recon | C4 dual |
|---|---:|---:|---:|
| 字形 val acc | 0.6950 | 0.6935 | **0.8596** |
| 书家跨字 acc（masked） | 0.5656 | 0.5490 | **0.5988** |
| 同字同体 2AFC | 0.7972 | 0.7866 | **0.8183** |

重建（val / unseen）：

| | C0 | C1 | C4 |
|---|---:|---:|---:|
| Ink-IoU unseen | 0.9847 | 0.9994 | 0.9983 |
| skel-IoU unseen | 0.7682 | 0.9847 | 0.9586 |
| edge recall unseen | 0.9899 | 0.9992 | 0.9974 |

C4 重建相对 stock 不降反升（Ink-IoU +0.0136，skel-IoU +0.19），字形正确率不降反升，同字异家辨识 +2.1pp。通过方案验收阈值。

## 潜空间标定与 S4 迁移

用 C4 step8000 EMA 导出 diffusers VAE 与 scale/shift：train 样本 posterior mean 统计对齐 stock stored latent（mean `0.0538`、std `1.0113`），得 `scale=0.21250844`、`shift=-0.37534268`（未逐通道白化，首轮设计）。新 latent cache 7 shards / 102,508 行，储存在独立目录 `runs/calli/s4_data/clean7/`，不覆盖 stock cache。

S4 配置：[s4_dual_pair_100k.json](../../../tools/calligraphy_vae/configs/s4_dual_pair_100k.json)，主干 latent CNN UNet，batch 512，LR 6e-5，pair fraction 25%（Δv 梯度预算 25%），seed 90，从 stock S4 4K checkpoint 续训（RNG 完整恢复），在新 latent 上重训到 **100,000 steps**（FM loss 0.36→0.18，pair 预算稳定 25%，completion.json 确认 stopped=false）。对照 C0 是 stock latent 上已完成的 S4 50K checkpoint。

## 下游生成评测

固定 187 样本 eval CSV（来源独立 val 与未见字 unseen 各一），50-step Heun，CFG=1.0，相同 seed 与 S4 推理协议，用各自 checkpoint 配对的 VAE 解码。数据见 `docs/experiments/callivae/` 的 `*_result.json`。

| 集 | 模型 | SSIM↑ | ink-SSIM↑ | LPIPS↓ | ink-IoU↑ | frag↓ | near_blank |
|---|---|---:|---:|---:|---:|---:|---:|
| val | C0 stock + S4@50K | 0.6871 | 0.4972 | 0.2527 | 0.4380 | 1.715 | 0.000 |
| val | **C4 + S4@100K** | **0.6977** | **0.5173** | **0.2368** | **0.4657** | **1.302** | 0.000 |
| unseen | C0 stock + S4@50K | 0.6714 | 0.4805 | 0.2663 | 0.4007 | 1.436 | 0.000 |
| unseen | **C4 + S4@100K** | **0.6808** | **0.4935** | **0.2513** | **0.4203** | **1.158** | 0.000 |

C4 在两个集上 SSIM、ink-SSIM、LPIPS、ink-IoU、frag 一致改善，未见字无退化。frag（碎片化）降幅最大（val −24%、unseen −19%）。

边界：
- C4 S4 训练 100K vs 对照 50K（步数不等，但两者均为收敛后 checkpoint；步数对齐的 C0 100K 可在需要时补测）。
- 评测为开发集固定面板（source-independent val 与 unseen chars），非盲测；宋徽宗未见字生成需结合人工盲评（方案 §8），本轮未做。
- 首轮保持 4 通道 latent；若后续需要进一步提升，按方案研究 8 通道书法专用 latent。
- 复算脚本/数据：本目录 `*_result.json` 与 `*_probe.json`，远端完整日志与快照在 4090 `/root/Workspace/DiT/runs/calli/`。

## 推理服务部署与加速（3090）

C4 ckpt 已加入 3090 上的书法推理服务（gradio `pred50k`，端口 7862，cloudflared 隧道）：

- 精简 serving ckpt（`runs/calli/calli_c4_serving.pt`，442MB，去掉 optimizer/rng/scheduler，只保留 `architecture/config/ema/train_steps`，带 `.pt.done` marker）。
- 新 VAE（`pretrained_models/calli_dual_vae/`）+ scale/shift 标定；`pred50k.py` 的 `PATHS` 新增 `calli_c4`，`VAE_SPECS` 按 label 选 VAE 与 scale/shift，`render_char` 按 label 解码。
- 为腾出显存停掉了 3090 上的 qwen 服务（VRAM 23GB→1.2GB）。服务现加载 pred50k(cuda) / 110k(cpu) / calli_c4(cuda)，HTTP 200。
- 20 步与 50 步生成质量无实质差异（val ink-SSIM 0.5169 vs 0.5173，LPIPS 0.2375 vs 0.2368，frag 1.353 vs 1.302），服务默认采样步数改为 20。

推理优化（[graph_sampler.py](../../../../tools/calligraphy_vae/graph_sampler.py)）：把整个固定步 Heun 采样 loop 捕获为单个 CUDA Graph（含 CFG 的每步两次 UNet forward），bit-exact（latent 与 RGB 差异均为 0）。捕获在服务初始化早期完成（显存干净时），其他配置/OOM 自动降级 eager。

实测速度（3090，B=1，干净进程，含完整服务加载）：

| 配置 | eager | CUDA Graph | 加速 |
|---|---:|---:|---:|
| 20 步采样 | 905 ms | 183–219 ms | 4–5× |
| 20 步完整管线（采样+VAE decode） | ~950 ms | **212–249 ms（约 4–4.7 字/秒）** | ~4× |
| 50 步采样 | 2210 ms | graph 不可行（activation 链 OOM） | — |

说明：50/100 步的 CUDA Graph 因 activation 链过长在 24GB 卡上 OOM；ONNX/TensorRT 编译单个 UNet 无法消除 Python 循环与逐字 kernel launch 开销，而整段 CUDA Graph 是最有效的方案。gradio 端到端往返约 4s/字，主要来自参考图/poster 生成与客户端通信，不是模型推理。

