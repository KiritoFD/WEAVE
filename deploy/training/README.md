# E-Core RGB 辅助目标消融

`deploy/` 中这组工具隔离 E-Core 的训练目标，生产推理包和 V35 checkpoint 不变。
训练端依赖冻结在 `snapshots/e_swd_source_v2.tar.gz`，避免正在改动的 `src/`、
`exp/` 在长作业中途改变行为。此处的“pixel/RGB objective”是对 S10 解码结果及
VGG、ConvNeXt、Oklab 或结构特征计算的辅助目标，不是直接 RGB 像素 L1。

每次更新，latent Huber + Haar 都在完整有效 batch 上计算。旧配方只对 batch 前
`pixel_micro=4` 项做 S10 解码与 RGB 辅助损失；target/source 解码不反传，预测图
解码反传。GSS、Oklab/VGG moments、VGG/CNX Patch-SWD 和 VGG/CNX feature GAN
分别提供结构、全局统计、局部 patch 分布和纹理判别信号。`latent_lcn_cost` 直接对
latent 通道的亮度投影施加局部对比约束，不调用 S10。

所有正式消融共用 `config.json` 里的 `objective_arms` 配方；SWD 计算与权重在所有臂均关闭。默认运行四臂，每臂同初始化、同数据顺序/强度/噪声、优化器、EMA 和 2,800 updates：

| mode | 保留的 RGB 项 | 和基线相比唯一移除项 |
|---|---|---|
| `rgb_no_swd`（基线） | moments + GSS + LCN + feature GAN | — |
| `no_gan` | moments + GSS + LCN | RGB feature GAN |
| `no_gss` | moments + LCN + feature GAN | VGG gray self-similarity |
| `no_moments` | GSS + LCN + feature GAN | VGG/Oklab channel moments |
| 历史 `latent_only` pilot | latent Huber/Haar + latent LCN | moments、GSS、GAN 与全部图像解码/特征计算 |

四个新臂相对 `rgb_no_swd` 做逐项 leave-one-out；不能将多个删项的差相加来推断组合效应。
历史纯 latent 结果作为外部参考列出，但它与本轮 step-zero 的 G/D/RNG 哈希不同，**不作为匹配因果对照**。五个比较结果采用 full Test750、Cross600 和 Same150，按 source 聚类 bootstrap；区间不包含训练 seed 方差。

老的 `swd_off`（像素监督权重为0但依然做 SWD 提特征/投影/排序）只留作历史实现，不应作为节省计算的臂。本轮 `disable_patch_swd=true` 同时关闭 Patch-SWD loss 与提取，且各臂保留相同的六头 GAN feature 路径（no_gan 只关 D/GAN 计算，不改 step-zero 的 D state）。

运行报告中的逐臂 `objective` 是机制清单，`rgb_decoder_used_during_training`、`swd_computation_disabled`、`peak_allocated_bytes` 与 `elapsed_seconds` 供质量/成本一起审查。所有臂均导出最终图像并用相同冻结 Test750 评测；Test750 已用于研发筛选，不能宣称 blind holdout。

## 冻结输入与代码

- 单一入口配置：`config.json`。相同的 loss/optimizer/data 合同写入每个 checkpoint。
- `snapshots/e_swd_source_v2.tar.gz` 是本次实际训练依赖的不可变源码闭包，
  对应完整逐文件 SHA、原工作树 SHA、Git HEAD、工作树状态和路径补丁说明。
  它包含当时尚未提交的主线重构文件，避免远端依赖随主线继续重构漂移。
- 本机 materialization：`runs/deploy_3060/e_swd/source_v2/`。
  使用前逐文件验 hash；所有项目导入必须来自此路径。根路径补丁仅让资产与输出
  使用 `WEAVE_ROOT`，不改变模型、求解器或目标函数。
- 固定 teacher：`pool_V22_clean.pt`，SHA256
  `d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591`。
  预检要求真实 1,500 个源 × 五目标、7,500 pair；不补造教师数据。
- `step_zero.pt` 保存共享 G、D、全部 RNG；CPU/GPU/采样器 RNG 可恢复。
  每个 step 的索引、强度、tier 和实际模型噪声进入哈希链，断点不会改变比较合同。

## 3060 上串行运行

由父级 tmux 管理，工作路径仍为 `/mnt/i/Latent_Style/WEAVE`。不要重复启动。

```bash
export WEAVE_ROOT=/mnt/i/Latent_Style/WEAVE
export CLEAVE_FROZEN_ROOT=$WEAVE_ROOT/runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/frozen
python3 -u -m deploy.training.run --stage queue --wait-lock \
  --bundle runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/bundle \
  --vgg /root/.cache/torch/hub/checkpoints/vgg16-397923af.pth
```

`queue` 等待同一把 `runs/paper_evidence_r3/f1/queue.lock`，拿到锁后再次检查 GPU
进程。依次跑所选每臂的2-step smoke、完整训练、lambda=.75全Test750无Same bypass
生成与评分，完整四臂队列最后输出逐项 source-cluster 2,000次配对bootstrap。评测由`evaluate.py`
使用已经验收的独立推理源码、同一S10和裁判。

smoke 会额外验证同一输入上的 SWD loss/gradient 确实变化、moments 保留、
所有六个 D 特征存在，并实际做 D backward；它不能代替正式质量验收。

首次只预检：`--stage preflight`。安全恢复须显式加 `--resume`，已完成阶段按
原合同跳过；source/config/asset/arm合同不一致会拒绝混跑。单臂latent-only运行
使用`--arms latent_only --disable-pixel-level`；默认配对需保留pixel级开关为false。
路径默认 `runs/deploy_3060/e_swd/pair_v1/`：`status.json`、每臂 progress、
200-step `resume.pt`、终点 `final.pt`、完整 raw/measured 和 `results.json`。
最终 checkpoint 不删除。

## 解释边界

结果报告必须明确 contrast 的两个配方、共享初始化/采样 hash、更新数和采样路径；
同时给 Cross600 内容/风格/Top1/LPIPS、Same150与source-cluster区间。单seed区间
只表示固定模型任务样本的不确定度，不代替训练seed重复；它也不自动成为现役Final
非劣门。pixel辅助目标可能改善真实解码端的结构/纹理，也可能增加过度纹理、内容
漂移和训练成本，应按上述分层比较决定保留范围。
