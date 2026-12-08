# CLEAVE R6.1 4090 训练与评测交接

**状态更新：2026-12-03 13:14（上海时间）。** 正式矩阵已完成 18/18 臂、56,700 次更新和 144 个 full750 端点评测（108 正确目标、36 错目标控制）；下方“12 月 2 日实测”仅保留首批八臂历史快照。额外 P111 曲线已核验 25/35 个 checkpoint、50/76 个新增评测、0/9 个正式复用；原 PID 与 tmux 已退出，日志以 `KeyboardInterrupt` 结束，未重启。完整结论见[实验结果汇报](CLEAVE_R6.1_RESULTS_20261203.md)，图见[canonical R6.1 分面](performance/figures/r6_1_canonical.html)。

## 配方与入口

[训练矩阵 JSON](../configs/training/r6_1_zero_copy.json)是 18 臂的配方入口：单卡 RTX 4090、seed 42、从随机初始化开始。P 有效 batch / micro 为 256 / 128，E 为 96 / 32，E 的像素 micro 为 4。P 关闭 S10 SWD，E 关闭 Patch-SWD；E 的三位臂名分别表示 Moments、GSS、GAN，`E000_L0` 额外关闭 latent LCN。各时长臂独立训练，**不是从较短臂 checkpoint 续训**。

配置使用 BF16 autocast、fused AdamW、`torch.compile` 和 GPU 端采样，CUDA Graph 关闭；没有显存上限或自动调小 micro 的回退。配置中的 `r6_zero_copy=true` 不等于整次运行已实证零数据搬运。

```powershell
python train.py --config configs/training/r6_1_zero_copy.json --plan-only
python train.py --config configs/training/r6_1_zero_copy.json --check
```

`--plan-only` 展开配方，`--check` 检查入口契约；两者都不训练，但会写 `resolved_plan.json`，不要在活动 run 的目录执行。正式启动使用冻结的原 JSON 去掉上述参数；只补指定臂时可用 `--only <arm_id>`，不修改训练配方。

## 12 月 2 日实测

[机读快照](performance/data/r6_1_matrix_snapshot.json)记录 64 个点：**48 个正确目标工作点、16 个错目标控制**。各点使用固定 `test750` 的 750 个唯一任务，S10 解码，Cross600 / Same150 均实测、无旁路。错目标点不进入 R6.1 前沿（[SVG](performance/figures/r6_1_training/r6_1_pareto.svg) · [交互图](performance/figures/r6_1_training/r6_1_pareto.html)）；从仓库根运行 `python docs/performance/plot_cleave_pareto.py --r6-1-results` 只重建 R6.1 分面，不覆盖生产基线图。快照的 `source_checkout` 标识 4090 上的历史工作树；用相对该工作树的 `eval_path` 和记录的 `eval_sha256` 追溯原始结果，本地克隆不必持有原始产物。

| 已评估臂 | 变化 | 更新步 | 训练时间（分钟） | 阶段墙钟（分钟） | 峰值分配显存（GiB） |
|---|---|---:|---:|---:|---:|
| P111 | 基线：Y16 全 batch 分母，LR `3e-4` | 3,500 | 38.99 | 52.83 | 12.007 |
| P_lr050 | 整条 LR 曲线减半 | 3,500 | 38.57 | 51.82 | 10.930 |
| P_y16_off | 关闭 Y16 损失 | 3,500 | 38.63 | 52.00 | 10.930 |
| P_y16_micro | 改用 microbatch 内的 Y16 分母 | 3,500 | 38.63 | 51.88 | 10.930 |
| P2500 | 独立短余弦周期 | 2,500 | 27.58 | 40.98 | 10.930 |
| P5000 | 独立长余弦周期 | 5,000 | 55.13 | 68.37 | 10.930 |
| E111 | Moments + GSS + GAN | 2,800 | 18.85 | 28.93 | 14.421 |
| E110 | 在 E111 基础上关闭 GAN | 2,800 | 15.05 | 25.07 | 11.134 |

阶段墙钟含评测和导出，不能当作纯训练耗时。额外的 P111 密集存档跑法（每 100 步一档，共 35 档）与正式 P111 的**有效 batch 同为 256**。物理 micro 从 128 增至 256 后，训练时间 2,339.4 → 2,332.2 秒，吞吐 383.00 → 384.18 样本/秒（**+0.31%**），峰值分配显存 12.007 → 22.07 GiB（**+10.06 GiB**）。这不证明增大有效 batch 有收益，也不足以判断瓶颈类型。

质量主分先分别在 Cross600 计算 DINO-C、DINO-S 的均值，再算 `-log(exp(-10*C) + exp(-15*S))`，**越高越好**。CSD Top-1、LPIPS 与 Same150 分开看：

- **P2500 对 P111**（`fixed_996`）：`s=1.00` 的 Top-1 从 56.67% 升至 62.67%，综合分却从 5.5074 降至 5.4624；`s=1.50` 的 Top-1 提升 13.17 个百分点，综合分下降 0.2886，LPIPS 升高 0.0088。缩短训练提升了这两档的目标辨识率，但**不是综合质量提升**。
- **P5000**（`fixed_996`，`s=1.00`）：综合分 5.3384、Cross600 Top-1 53.33%、Same150 Top-1 64.00%，均低于 P111。该单 seed 对照不支持“训练越久越好”。
- **E110 对 E111**（`fixed_994`，`λ=0.75`）：关 GAN 后 LPIPS 由 0.4425 降至 0.4088，综合分由 6.4017 降至 6.2659，Top-1 由 43.33% 降至 30.83%；这是保真与目标辨识的权衡，不是全指标提升。

12 月 3 日补齐的十个 E 臂已有 80 个新端点评测；加首批 E111/E110 后共 12 臂、96 点，所有逐任务结果均为 750/600/150 且 task/style 顺序匹配，见[续跑质量台账](performance/data/r6_1_e_continuation_20261203.json)和[E 臂 Pareto 图](performance/figures/r6_1_training/continuation_20261203/r6_1_e_continuation_20261203.html)。按 fixed_994、`λ=0.75` 比：E111 的 Q 为 6.40166、Top-1 43.33%；E101 为 6.38104、45.83%，E011 为 6.39671、33.00%，二者没有超过基线 Q。E001 则为 Q 6.41424、Top-1 39.67%，有小幅 Q 收益但目标辨识率下降。E100/E010 与 E001/E101/E011 使用同一 generator step-0；GAN 关闭时 discriminator 不构造，E010 的 CNX 配置差异经代码门控后不改变实际执行图。

## 早停证据与部分曲线

CPU 探针使用 15 个固定任务（12 Cross、3 Same），目标画派**全为 Early Renaissance**，不是五画派 test750。400/800/1200/2000/2800 步的 CPU 面板 Q 为 6.93793/6.98741/7.08524/7.07474/7.04359；前四个点的权重 SHA 可与 GPU dense manifest 核对，第五点没有 CPU weight SHA。探针实际复用的草稿为 `lambda=0.50`（JSON 名义值 `.75`），tau0=.79、内容引导 3.0；正式 s=.85 曲线使用草稿 .75、tau0=.74、引导 3.6。interaction RMS 随 step 严格上升；其排序与正式 Cross600 Q 在前四个已确认相同权重上同为递增，不能区分 RMS 和 step 的预测信息。完整证据、历史 gate 条件和 CPU 复算计划见[R6.1 早停报告](CLEAVE_R6.1_EARLY_STOP_PLAN_20261203.md)及[机读分析](performance/data/r6_1_early_stop_analysis_20261203.json)。

历史内部门控确实存在：它同时要求 gate 正增量与共享骨干 LL/HF 梯度比单步下降达到阈值；旧模型有独立 LH/HL HF route 和 LL/HF loss。seed7 和绝对 batch8 轨迹是完整序列事后重放选择的 epoch，没有真实 stop 请求；其他已触发 trace 也只证明旧架构的状态机可以运行，不能把 .65 阈值搬到 R6.1 的 FiLM/SPADE + Pseudo-Huber/Y16 训练。

full750 曲线计划为 **76 个新点 + 9 个 formal 复用点**：35 个 P256/micro256 numbered EMA × s=.85/1.0 共 70；三正式端点补 s=.85 共 3；另三个 micro128 matched 点测 s=1.0。已有 formal fixed996 s=.60/1/1.5 共九点按 SHA 复用；wrong s085 不是正确 s=.85。13:14 核验[曲线快照](performance/data/r6_1_p_checkpoint_curve_test750.json)：25/35 个 dense checkpoint、50/76 个新评测，0/9 个复用。缺十档双强度和六个补测。第 2200 步仅留下不完整目录，无 `eval.json`，不计完成；PID 2153398 与 tmux `r61_checkpoint_curve_20261203` 均已退出，日志末尾为 `KeyboardInterrupt`，没有可靠退出码记录。

无运行中的曲线任务或当前 ETA。按停前约 201 秒/双强度档，未来如重新获准恢复，26 个新评测约需 44 分钟，另计初始化、复用核验和失败点处理。两档 s=.85/1.0 的已测最高 Q 分别在 2800/3200 步；2800 是已测子集的回顾 minimax-regret 点（最大 Q regret .003843，节省 20% updates），并非在线规则或完整曲线保证。

正式运行要从冻结R6.1树导入evaluator/model/eval代码；`--source-root`不切换模块。evaluator SHA、28个源模块SHA、LF归一化tasks SHA和eval SHA均门禁。资产按实际resolver从 `/root/Workspace` 与 `/root/Workspace/eval_cache` 读取。远端 `--check-inputs` 验证76新/9复用、无缺项；结果只写隔离curve目录，不覆盖正式训练run。

本地 CPU `--plan-only` 已展开为 **76 个新点 + 9 个正式端点复用点**，不触碰 CUDA。除 3 个已作为端点主点的 `s=1.00` 结果外，3 个正式端点在 `s=0.60/1.50` 的旧结果也会按 SHA 校验后加入曲线 JSON；它们同时保留在历史快照中。

曲线只描述单seed、单条固定P111轨迹在test750 dev协议下随步数的响应；按最高点选训练终点属于探索分析，不能替代独立seed、预注册holdout或在线stop-regret验证。

## 04:00 交接与恢复

1. 本轮于 12 月 3 日 04:00（Asia/Shanghai）之后恢复；07:45–07:49 首次只读核查见 GPU 空闲，ShanShui CPU 下载未触碰。
2. 原正式 E101 状态仍写 RUNNING、但 trainer PID 已退出；读取 step1600/2800 周期 `resume.pt` 并核 recipe/EMA/pair/init 后，在隔离 run 接续到终点，原树与旧锁未覆盖。E100/E010 GAN-off 时 D=None 为预期，E010 的 CNX request 差异不改变执行图，不需重训。
3. **E001、E000、E000_L0 已各训练完 2,800 步并完成 8/8 full750 评测**；训练时间/峰值分配显存分别是 `14.06 min / 16.403 GiB`、`5.92 min / 4.103 GiB`、`5.75 min / 4.103 GiB`。后续 E2000、E4000、E000_4000 也已完成训练及各 8/8 full750 评测，不再处于队列中。旧单臂 JSON 多带 P-only `archive_checkpoints` 字段而在解析时失败；runner 配置移除不活跃 P 字段后，五臂 E 配方逐项与原矩阵匹配。正式 P 每百步 EMA `*.pt` 是推理存档，不是 optimizer/RNG 恢复包。

E100/E010 的 generator step-0 与正式初始化逐张量相同；GAN-off 时 discriminator 与 optimizer 不构造，CNX 开关不进入实际图，因此无需重训。旧台账对此的相反判断已更正。

4. 12:00 历史快照中，E2000/E4000/E000_4000 的新增 24 项 full750 已核验，曲线 worker 当时仍在隔离 tmux；13:14 核查已确认该 worker 与 tmux 均退出。曲线台账位于 `/root/Workspace/WEAVE_r61_e101_resume_20261203_0400/runs/r6_1_zero_copy/checkpoint_curve/P256_dense_early_stop_test750_20261203/checkpoint_curve.json`，最后更新 12:51，SHA `e079a272276866ca411562c6e6acc5e7a53eb54c7ca8baa8c034cd9a4065cbaf`。后续只有重新获准用卡才继续；仍须先核实际进程与已存在的逐点 SHA，不能因 SSH 超时、显卡瞬时空闲或锁文件重复启动。

原矩阵 960 分钟预算是队列范围，不等于任一续跑调用的新预算或剩余 ETA；每个隔离单臂都要区分自己的有效更新数与阶段墙钟。
