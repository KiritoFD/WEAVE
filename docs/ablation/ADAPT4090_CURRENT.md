# 4090 新数据集实验运维状态（2026-12-09）

用户要求继续训练，从未要求停止；不可自行停止、删除 checkpoint 或评测图。
全部 CUDA 作业放在远端 tmux，同卡串行；保留 DiT 服务及其 tmux 会话。

## 正在执行

- 连接：`ssh -J 48 4090`；直连 `ssh 4090` 当前间歇超时，不能据此判断作业停止。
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
- 旧 `eval_queue.sh` 曾等待不存在的 `r5_score750_corrected.done`，P2A 评测因此未启动。14:39 已在 tmux 单独挂起 `p2a_eval_recovery.sh`，负责验证 R5、串行运行 P2A 的 generate 和 score，再逐臂校验并归档。
- `eval.status`、`all_eval.done`：评测阶段与完成标记。
- 旧恢复监督脚本曾残留等待循环；需要确认它们不覆盖当前评测状态文件，也不触碰活动进程。
- 每小时运维计划已启用，ID `scheduled-task:e98ce6e9-07ce-471e-92d2-d6d594fed886`。
- 训练输出保留每臂 `status.json`、`train_progress.json`、周期 resume 和最终 resume。

失败时先读当前阶段日志与进程/tmux，再最小修复并从未完成阶段续接。
不要直接重跑整个 train_queue.sh；它有新配置独占创建操作，已完成 P/teacher 也不该重复。
绝不运行旧 `tmp/adapt_pipeline.sh`，绝不覆盖共享 `pool_V22_clean.pt`。
远端两 release 仍用原先已成功跑过 P2A E 的主线补丁；训练期间不要覆盖其 src/train 或配置。
其逐文件快照已回收到本机 `tmp/weave_adapt_proven_20261209.tgz`；本机恢复了这些补丁，并只删去一段不可达 smoke 分支以保持 E 文件 <1500 行。

## 750 图与 CSD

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
- 两套真实任务表的 CPU preflight 通过：750 tasks、150 sources、600 cross，CUDA 未初始化。R5 的9个臂已各生成750张并完成逐行评分；P2A 正在同一块4090上串行生成和评分。
- 结果：各 release `runs/adapt_<dataset>/eval750_20261209` 及 `.tgz`；完成后拉回本机，两套各臂都应750张，保留逐行指标和协议。
- R5 Cross600已从9个`eval.json`复核（每臂N=600）：E λ=.50/.75/.90/1.00 的 CSD Top-1 为8.67%/10.17%/11.33%/26.50%，DINO-S为.4768/.4871/.4916/.5085，DINO-C为.8703/.8536/.8332/.7013；P s=.60/.85/1.00/1.25/1.50的 CSD Top-1 为13.83%/19.50%/28.17%/48.50%/69.17%，DINO-S为.4986/.5285/.5573/.5686/.5679，DINO-C为.8491/.7886/.6808/.5314/.3933。所有每臂750图/750行已验证。
- 第一次R5生成因P-Core y16从64px而非512px源图构造，被中止并移入`ops/failed_generation_20261209/`保留；修复后9臂均重新生成、重新评分。训练checkpoint未变。
- baseline（StyleGallery/Qwen-Image等）在两数据集主实验评分、结果回收之后再做，不与主线争GPU。

3060 不稳定、优先级低；其当前 worker 未确认，禁止因 SSH 超时推断停机或盲目重启。
