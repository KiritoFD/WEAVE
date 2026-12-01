# E-Core SWD 的干净配对实验

此目录实现新的、同初始化 V35 配方实验。生产 `deploy/` 配置与 checkpoint 不变。
它不是原历史训练轨迹的复现：本次显式固定 G/D 初始化种子，3060 上 micro=8、
effective batch=96、pixel micro=4。两臂都训练 2,800 updates、相同数据/噪声/
采样器/优化器/EMA，并保留 moments、结构项、GAN 和六个 VGG/CNX 判别头。

唯一变量：`swd_off` 把 `w_vgg_swd=.22`、`w_cnx_swd=.28` 置零。
两臂始终完整计算 SWD，因此这是质量消融，不声称省去 SWD 计算的训练加速。
不调用历史 `disable_swd=True` 组合开关。后者会连带改变 moments/D 路径。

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
进程。依次跑两臂 2-step smoke、各自完整训练、lambda=.75 的全 Test750
无 Same bypass 生成与评分，最后做 source-cluster 2,000 次配对 bootstrap。
评测由 `evaluate.py` 使用已经验收的独立推理源码、同一 S10 和裁判。

smoke 会额外验证同一输入上的 SWD loss/gradient 确实变化、moments 保留、
所有六个 D 特征存在，并实际做 D backward；它不能代替正式质量验收。

首次只预检：`--stage preflight`。安全恢复须显式加 `--resume`，已完成阶段按
原合同跳过；已有 source/config/asset/protocol hash 不一致会拒绝混跑。
路径默认 `runs/deploy_3060/e_swd/pair_v1/`：`status.json`、每臂 progress、
200-step `resume.pt`、终点 `final.pt`、完整 raw/measured 和 `results.json`。
最终 checkpoint 不删除。

## 解释边界

结果比较 SWD-off 减 SWD-on；不能据此直接换掉生产模型，也不能仅因均值改善
宣布非劣。正式报告须同时给 Cross600 内容/风格/Top1/LPIPS、Same150，
以及整组置信区间。生产删减还需对照现役 Final 的完整质量门。
