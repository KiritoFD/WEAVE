# 4090 新数据集实验运维记录（2026-12-09 18:25 快照）

> 本文是 18:25 的现场操作快照，不代表当前实时状态。训练与两套 Test750 评分后来均已完成；最终指标见[结果报告](ADAPT4090_RESULTS_20261209.md)。远端图片、features 与 checkpoint 完整包仍未全部回收，不能把 summary 文件回收写成图像交付已完成。

用户要求继续训练，从未要求停止；不可自行停止、删除 checkpoint 或评测图。
全部 CUDA 作业放在远端 tmux，同卡串行；保留 DiT 服务及其 tmux 会话。

## 当时观察到的运行状态

- 连接：直连 `ssh 4090` 当前可用；此前 `ssh -J 48 4090` 在大文件传输期间断开。
- GPU：RTX 4090，UUID `GPU-479cbf27-7957-1ecf-37ed-b31fd8efa3ab`。
- tmux：`adapt4090_main`。锁：`/root/Workspace/.weave_adapt_gpu.lock`。
- R5 release：`/root/Workspace/WEAVE_ADAPT_R5`；P2A release：`/root/Workspace/WEAVE_ADAPT_P2A`。
- Python：`/opt/conda/envs/cu121/bin/python`；裸 `python` 是 Python 2，不用。
- R5 准备已完成，用时 311 秒，每类 880 train + 60 holdout，共 4400/300。
- R5 P 两步 smoke 已通过；P-Core 3500 步已完成，26.67 分钟，peak VRAM 4.626 GiB。
- 持久训练队列：R5 P3500 → self-distill teacher7500 → R5 E2800 → P2A E2800。
- R5 teacher7500 和 E-Core 2800 步已完成；E 用时 20.45 分钟，peak VRAM 12.696 GiB。
- P2A P3500、teacher7500 和 E-Core 2800 步均已完成；P2A E 使用新名 `adapt_p2a_e_restart_20261209`，没有覆盖旧 FAILED 运行。P2A cache 是 9357 train / 300 holdout，非平衡抽样。

## 状态和恢复

操作目录：`/root/Workspace/WEAVE_ADAPT_R5/runs/adapt_r5/ops`。

- `queue.status`、`events.log`、`r5_p_train.log` 等：当前阶段、时间戳、原始 traceback。
- `train_queue.sh`：当前串行队列；`prepare.done`：准备成功；`all_training.done`：两套 P/E 训练完成。
- R5 `all_eval.done` 存在。P2A 的 `all_eval.done` 标记缺失，但九臂逐臂 `eval.json`、图片、指标归档均已生成；收集器已验证两套归档。标记缺失应在逐项回收后用实际文件判定，不能据此重复评测。
- `eval.status`、`all_eval.done`：远端阶段状态与完成标记；P2A `all_eval.done` 缺失，但九臂逐项文件与归档完整。
- 旧恢复监督脚本曾残留等待循环；需要确认它们不覆盖当前评测状态文件，也不触碰活动进程。
- 每小时运维计划已启用，ID `scheduled-task:e98ce6e9-07ce-471e-92d2-d6d594fed886`。
- 训练输出保留每臂 `status.json`、`train_progress.json`、周期 resume 和最终 resume。

失败时先读当前阶段日志与进程/tmux，再最小修复并从未完成阶段续接。
不要直接重跑整个 train_queue.sh；它有新配置独占创建操作，已完成 P/teacher 也不该重复。
绝不运行旧 `tmp/adapt_pipeline.sh`，绝不覆盖共享 `pool_V22_clean.pt`。
远端两 release 仍用原先已成功跑过 P2A E 的主线补丁；训练期间不要覆盖其 src/train 或配置。
其逐文件快照已回收到本机 `tmp/weave_adapt_proven_20261209.tgz`；本机恢复了这些补丁，并只删去一段不可达 smoke 分支以保持 E 文件 <1500 行。

## 750 图与 CSD（历史执行记录与最终状态）

- 4090 已有 CSD，非缺失；CPU mmap 核对 297 个权重键，文件 2,438,228,893 bytes。
- 路径：`/root/Workspace/eval_cache/hf/models--tomg-group-umd--CSD-ViT-L/snapshots/5bc26a6fb0487f3f00a2a7313135103a005b1b67/pytorch_model.bin`。
- 必须设 `WEAVE_EVAL_CACHE_ROOT=/root/Workspace/eval_cache`；CLIP、DINO 同根缓存也已核对。
- 不要误设成 `/root/Workspace/WEAVE/eval_cache`，不要再以裁判缺失为由停止训练。
- 两套任务表都已写入各 release 的 `runs/adapt_<dataset>/board_20261209/tasks_750.json`，750 唯一短 ID，150 source × 5 target，600 cross + 150 same。
- 生成用 S10、512px/64×64 latent，符合实际主线训练尺寸；P2A 原图为256，不声称原生256训练。
- E 的4档强度和 E→A3→P 的5档强度各生成750图；P draft_lambda 取主线 schedule，y16 结构条件从512px源图经luminance下采样生成，与训练cache一致。
- 主线冻结 CSD/DINO/CLIP/LPIPS；使用各数据集测试参考集并逐源排除自身，不能使用旧 Core5 prototype。
- 评测代码在训练完成并取得 flock 后才部署，不能覆盖活动训练使用的源码。
- 修正版本评测包 `ops/adapt_eval_code_20261209_corrected.tgz` SHA256：`f0f54b52d233e016e96b56cf8e17674ae89fd102d0445193fc911b3f2ca9897f`。
- 两套真实任务表的 CPU preflight 通过：750 tasks、150 sources、600 cross，CUDA 未初始化。R5 与 P2A 九臂均已各生成750张并完成逐行评分。
- 远端验证归档位于 `.../ops/delivery_20261209/`：R5 tar 2,760,693,760 bytes，SHA256 `745da3596170c8a2841f7913f58e6b6a24dbfc2ca8a8d2ec0062865be8d128a3`；P2A tar 2,548,797,440 bytes，SHA256 `447bfddd4144ee0bb100ed1260a662eef803cd14449db9b30cb025371003d84e`。分别拆为165与152个16MiB分块，各块有SHA256。13,500张PNG均在远端逐张校验为512×512，并生成图像清单。
- 本地 `runs/adaptation_20261209/{manifest.json,r5_metrics.json,p2a_metrics.json}` 已回收，约2.9MB、1.35MB、1.20MB。图片、features、checkpoint完整归档的分块传输尚未完成；这部分不能称为已回收。
- R5 Cross600已从9个`eval.json`复核（每臂N=600）：E λ=.50/.75/.90/1.00 的 CSD Top-1 为8.67%/10.17%/11.33%/26.50%，DINO-S为.4768/.4871/.4916/.5085，DINO-C为.8703/.8536/.8332/.7013；P s=.60/.85/1.00/1.25/1.50的 CSD Top-1 为13.83%/19.50%/28.17%/48.50%/69.17%，DINO-S为.4986/.5285/.5573/.5686/.5679，DINO-C为.8491/.7886/.6808/.5314/.3933。所有每臂750图/750行已验证。
- 第一次R5生成因P-Core y16从64px而非512px源图构造，被中止并移入`ops/failed_generation_20261209/`保留；修复后9臂均重新生成、重新评分。训练checkpoint未变。
- 协议边界：P2A源图原始尺寸256，但评测/训练输入为512；P2A latent cache是9357 train / 300 holdout，非原计划平衡540/50。P y16实际由512px源RGB转亮度并下采样生成。它与训练条件一致，但主线 `exp/v35_final/common.py` 评测实现用 `project_latent_y16_lcn`，本次不是字节级相同的released-mainline y16评测路径；报告须披露此偏差。
- 结果初读：P2A P_s1.50 Cross600 CSD Top-1 98.83%，但DINO-C .3472、LPIPS .6420；R5 P_s1.50为69.17%、DINO-C .3933、LPIPS .6434。增大强度提高风格分类，同时牺牲内容保持，不能只凭Top-1称全面胜出。R5主要弱项为 Romanticism（P_s1.50 48.3%）、Symbolism（55.0%）。
- baseline（StyleGallery/Qwen-Image等）需待本地完整回收并补齐依赖资产后再做，且不与主线争GPU。

3060 不稳定、优先级低；其当前 worker 未确认，禁止因 SSH 超时推断停机或盲目重启。


## 基线侦察

- StyleGallery runner/manifest脚本已有：`docs/baseline/StyleGallery/`。4090当前未找到其clone、SD1.5/DINOv2/LCM权重；两数据集 `curated/test` 参考目录及 `photo/test` source目录在远端为空，不能启动新协议基线。
- Qwen入口已有：`exp/v28_unified/eval_qwen_turbo.py`，但绑定旧tasks/style-gallery manifest。4090有31GB Qwen-Image-2.1 BF16原始权重，未找到既有配置所需Turbo bnb4权重及依赖环境；不可把它冒充成既有Qwen-Turbo baseline。
- 后续先恢复两套source/reference、输出图与checkpoint；随后按相同task IDs补齐baseline资产/适配，并继续保持tmux、4090串行和同一指标协议。
