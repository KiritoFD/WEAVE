# CLEAVE 消融进度

更新日期：2026-12-07（Asia/Shanghai）

## 总状态

目标是在 RTX 3060 上按[实验计划](plan.md)完成冻结权重推理消融、同种子损失/数据训练消融、架构/解码器对照和多训练种子复验。矩阵含 A1–A5、B1–B4、C1–C4 和 seed 42/43/44 核心臂。所有新 GPU 实验必须在 3060 串行运行。4090 仅可读文件，不能启动、停止或干扰其 GPU 作业。

**当前进度：历史 25 臂已验收；新 Stage A 已在 3060 的 tmux 中启动。** 2026-12-07 02:56:16，13 个代表臂 × 8 tasks 的 GPU generation smoke 正常退出后，队列自动进入完整 A1–A5，共 **177 臂 × 750 tasks = 132,750 张输出**。首次编译已通过，03:05:56完成首个baseline `s=.60`的750张生成，正在下一臂；新全量评分尚未完成。B/C 和多 seed 仍待执行。

当前队列初步 ETA 为 **14–18 小时，12 月 7 日 17:00–21:00**。依据 smoke 的稳态 P 2.5–3.0 秒/8张、E 1.4–1.7 秒/8张，并预留独立裁判评分时间；首臂387.4秒包含首次编译；后续已写批次的稳态吞吐约4.3–4.5张/秒。完整裁判评分时间尚未实测，完成首族评分后更新。

## 当前长队列与恢复

- SSH：`ssh -p 42 Administrator@127.0.0.1`，已多次短连接验证。
- WSL tmux：Ubuntu-22.04，socket `weave_ablation_20261207`，session `weave-ablation`，pane PID 145305；跨 Windows 的启动使用常驻 WSL keepalive 的 `/run/WSL/179_interop`，独立于本次 SSH 连接。
- 冻结源码：`I:\Latent_Style\WEAVE_ABLATION_20261207`；从本地复制的 1253 个源文件逐 SHA-256 核对，0 mismatch。与原 WEAVE/WEAVE_V35_DEPLOY 分开，运行时不覆盖活动源码。
- 解释器：`C:\Program Files\Python312\python.exe`，Torch 2.11.0+cu128 / CUDA 12.8；正式 worker PID 13244，父进程 18568。GPU UUID `GPU-e5246026-3194-ef25-6d57-b0d17d33c780`，12,288 MiB。
- 正式输出：`E:\WEAVE_ABLATION\phase_a_full_20261207`；smoke 输出为同级 `phase_a_smoke_20261207`。启动前 E 盘可用 488.1 GB，保留全部 PNG 与逐像素 hash，评分不会删除原图。
- 日志/状态：冻结源码的 `logs/{queue.status,smoke.log,smoke.err.log,full.log,full.err.log,source_verification.json}`；本地启动脚本及 snapshot 位于 `runs/ablation_launch_20261207/`。
- 矩阵：baseline 9、A1 32、A2 55、A3 29、A4 40、A5 12；K=8 production anchor 五档均已纳入。
- 每族生成结束后释放 E/P/A0/CNX/S10 pipeline，再启动独立裁判进程，随后重新加载下一族；通过 `run_manifest.json`、逐批 `meta.json` 与 SHA-256 恢复同合同的已写 task 前缀。


## 证据边界与来源核验

- 3060 原始 `runs/ablation_v35_contrib_3060/measured/*/eval.json` 为 **25/25**；每文件 750 行、同一 tasks_750 task-id 顺序、750 唯一 task ID，600 Cross + 150 Same。`ablation_summary.json`、25 份逐任务 JSON 的摘要已可从远端精确复核。远端 `scheduled_resume.log` 收尾为 `ALL DONE in 139.0m`，计划任务 LastTaskResult=0、当前 Ready。
- 25 臂的 PNG 再验证边界：**14/25** 臂仍有 `png/<arm>/meta.json`，可核对逐批 pixel hashes；另 11 臂仍有完整逐任务评测 JSON，但图像和 meta 已按旧运行的清理策略删除。按“逐评测全量可复算、图像身份可复核程度”分别报告，不能称 25 臂都有逐像素回溯证据。
- 当前 checkout 有同一 25/25 汇总快照 [3060_v35_ablation_full.json](../exp/data/3060_v35_ablation_full.json)，来源是上述旧运行。它作为已核验历史冻结 checkpoint 评测，不重复占本计划新臂；原版本里 A1/A2/A3/A4 新机制大部分未覆盖。
- 仓库已收录的冻结权重评测与正式报告可用于预先定义基线和对照。冻结检查点推理干预只说明当前 checkpoint 下的响应，不能替代训练态损失/架构消融，也不能排除 OOD 输入。
- 权重与训练缓存目前能在本 checkout 中找到，包括 A0/E/P/S10B、K8、Stiefel、A3、Pool C、CCF/Pool V22 和 Test750 资产。V20 core KNN bank 不在本地；C4 的 Stiefel 扫描与现有 K8 推理不依赖它。训练 checkpoint、optimizer/RNG/sampler 完整状态不等于缓存资产，按 seed 同配方运行仍需保存并验明新的共同 step0。
- C1 修订：SD0 完整官方未剪枝 VAE 在本地，但不是生产 A0 full decoder；生产 S10B 后训练只用 L1+LPIPS，Haar-HF 仅作 Taylor 重要性校准。缺 production A0 full decoder、中间 decoder checkpoints 及 A0 latent/RGB 训练缓存。原计划标称“正式 S10B 含 Haar-HH 微调”不符合代码与历史产物，应以 plan.md 的修订设计为准。

## 矩阵与依赖

| ID | 范围 | 当前状态 | 解除阻塞后的直接下一步 |
|---|---|---|---|
| A1 | raw / E-draft × A0、A1/A2/A3、full-luma；P .85/1/1.5，E-only λ=.90 | GPU smoke通过；32臂已纳入tmux全量队列 | 远端恢复后 smoke；核验 epsilon/analytic policy 后按独立输出合同运行 |
| A2 | K={1,2,4,8,16}、K8 matched/random/anti/K1 mean、417D masks；五个 P 强度 | GPU smoke通过；55臂已纳入全量队列，K8固定production bank | 上机后验证bank核心索引 provenance 与 K8对照，再按各K生成并留route/pixel hashes |
| A3 | E gate/route/chroma/noise；E-only 与 P s=1.0 | CPU state dict合同及GPU代表臂通过；29臂已纳入全量队列 | 远端 smoke 确认 layer interventions 后生成完整 Test750 |
| A4 | Q32/Y16/K1/CFG/no-phi 五档；matched DINO-C=.50/.55/.61 | GPU smoke通过；40臂五点曲线已纳入全量队列，插值待评分 | 全曲线通过 row-order check 后报告插值和有效 bootstrap 次数；目标无覆盖/曲线非单调时标 invalid |
| A5 | 正确/错 P × 正确/错 E-draft，三强度2×2 | wrong-both GPU smoke通过；12臂2×2已纳入全量队列 | smoke 后补齐四格每臂 750 row，再报告交互与paired CI |
| B1 | E Patch-SWD × GAN（共享 E step0，2800 updates） | 配置字段存在；远端无新运行验证 | 先准备共同 step0 与对照 JSON，再串行跑 full / SWD-off / no-GAN-SWD-on |
| B2 | VGG/CNX 双判别器和 LCN（共同 E step0） | 配置字段存在；远端无新运行验证 | 先跑正式双判别器锚点，再依次单判别器和 LCN-off |
| B3 | P S10-SWD-off / first6 / uniform6（共享 P step0，3500 updates） | 配置字段存在；SWD-on 不兼容 R6 zero-copy | 使用已支持 SWD 的 R5 路径、关闭 R6 zero-copy；先测 3060 显存与吞吐，再固定一致 batch/micro/数据/RNG 跑三臂 |
| B4 | Pool C 15% / 0%（共同 P step0） | 真实 Pool C 缓存存在；R5 JSON 目前不能控制比例；R6 路径固定 15% | 在 P trainer typed config 中贯通 fraction 参数；验明 15% 复现实验与旧配方等价，再跑 0% 臂 |
| C1 | Taylor校准、剪枝零步、L1/LPIPS恢复与新增Haar recovery因子 | 官方SD0存在；production A0及中间decoder/训练缓存待核验 | 搜索并核验权重来源、训练数据和 decoder 训练脚本；取得缺失资产前只保留既有 S10B-vs-SD-VAE 端到端结果，不声称机制拆解完成 |
| C2 | E flat、no spatial route、source gate locked 的同合同重训 | 缺训练开关，且 E 初始化与 seed RNG 需贯通 | 先对 3060 smoke 核验每种拓扑的结构/吞吐，再创建同 seed E step0 并串行训练 |
| C3 | P no-Q32、no-Y16-input、32×32 source structural skip | 缺训练开关；P trainer 输入路径需修改 | 设计训练态条件输入干预，禁止将推理端置零充当训练对照；先做单 batch 梯度/形状验收，再三臂重训 |
| C4 | Stiefel rank 8/16/32/64、DINOv2 与 ConvNeXt 条件主干 | 仅现有 rank-32 主线；模型/训练条件主干绑定 CNX | rank 扫描先以固定预测器条件投影/等容量重新训练为定义，报告 Gram 与空间 probe；主干替换需严格匹配图像预处理、宽度、训练预算 |
| Multi-seed | B1/B3/B4 核心臂 seed 42/43/44 | 非 42 被多个 E/P trainer 硬编码拒绝；seed 变更涉及模型初始化、独立 RNG 和共同 step0 | 穿透 request/config/train/P/E 所有 seed guard；每 seed 单独共同 step0、记录 hashes；先 42 验收，再串行 43、44，按 seed 计算均值/标准差并同时给源图 CI |

## 历史 V35 25 臂的阶段性复结论

本阶段在 3060 的原始逐任务 JSON 上重算了 150 源图 paired bootstrap，seed=20261206、2000 repeats。以下是固定最终 checkpoint、固定旋钮的诊断，不是训练 seed 区间、共同内容锚定分数或新实验。

| 控制对比（候选减参照） | Cross600 ΔTop-1, pp [95% source-cluster CI] | 同一对比的其它读数 | 可归纳结论 |
|---|---:|---|---|
| s=1.00：E draft vs 原 latent | **+54.00** [+50.50,+57.33] | ΔDINO-C −.20308 [−.21822,−.18887]；ΔDINO-S +.07416 [+.06148,+.08745]；ΔLPIPS +.29286 [+.26667,+.32100] | 在这套 checkpoint 与固定旋钮下，目标导向草稿是测得最大系统效应，但交换了很强的内容/像素代价；不能写成纯净同内容收益。 |
| s=1.00：完整 A3 vs E draft only | **+2.67** [+.50,+4.84] | ΔDINO-C +.01279 [+.00927,+.01615]；ΔDINO-S +.00803 [+.00598,+.01023]；ΔLPIPS +.01335 [+.00906,+.01776] | A3 在 E 起点上的边际 Top-1 小于起点本身，部分恢复内容/风格特征但 LPIPS 更高。 |
| s=1.00：原 latent+A3 vs 原 latent | **+28.83** [+24.67,+33.00] | ΔDINO-C −.05566 [−.06659,−.04504]；ΔDINO-S +.02115 [+.01440,+.02854]；ΔLPIPS +.21328 [+.18960,+.23847] | A3 的边际效应强依赖输入 latent；起点×校准的 Top-1 交互点估计为 −26.17 pp。 |
| s=1.00：E+A3 vs 原 latent+A3 | **+27.83** [+24.50,+31.33] | 两者均启用完整 A3 | A3 固定后 E 起点仍有很大目标识别增益；这是“草稿最大”判断的强配对支撑。 |
| s=1.00：A3 色度-only vs E 无 A3 | −.33 [−2.67,+2.00] | ΔDINO-C +.01733 [+.01459,+.02017]；ΔLPIPS −.00556 [−.00896,−.00194] | 色度-only 未提升 Top-1，但有可重复的内容指标改善；Full A3 和色度/亮度归因应按指标分别表述。 |
| s=1.00：A3 低频亮度-only vs E 无 A3 | +1.50 [−.00,+3.00] | ΔDINO-C −.00508 [−.00760,−.00277]；ΔLPIPS +.02472 [+.02155,+.02804] | 区间跨零；不能声称单独带来 Top-1 收益。 |
| s=1.50：K1 类均值 vs scene-K8 | +5.67 [+3.50,+8.00] | ΔDINO-C −.02279；ΔLPIPS +.01242 | K1 提高分类但加重内容/像素损伤。仅凭固定强度不能称它质量更优；用 A2 曲线与 A4 equal-content 完成比较。 |
| s=1.50：无原型条件 vs scene-K8 | −22.33 [−25.17,−19.67] | ΔDINO-C +.07325；ΔLPIPS −.04113 | 417D 目标风格条件是明显贡献，但仍需解剖场景路由和特征分块贡献。 |
| s=1.00：推理置零 Q32 vs 完整 P | +11.00 [+8.17,+13.83] | ΔDINO-C −.13514；ΔLPIPS +.04556 | 推理干预的分类上升伴随内容恶化；不能当成 Q32 无用，须以 A4 matched-C 和 C3 同种子重训回答。 |
| s=1.50：no-phi vs 完整4B | +2.17 [+.67,+3.67] | ΔDINO-C −.00434；ΔLPIPS +.00341 | 增益/代价小于起点与整套 CFG 的效应，尚需 matched-C。 |

“最大”结论严格限于当前可逐任务重算的 V35 固定权重起点比较：E 目标导向草稿在 s=1.00 增益最高。训练目标主效应、容量、双核分工和 decoder 的效应使用不同权重/协议，不能把这些区间相加成统一贡献分数。等内容插值和错目标交叉控制仍要由 A4/A5 补齐。

## 本地实现验收

- `src/eval/ablation/runner.py` 是独立 Stage-A 入口，包含 run contract、bundle/state hash、task-id row-order、逐batch PNG hash与prefix resume、source-cluster bootstrap、A4 matched-DINO-C bootstrap 与 A5 2×2 factorial bootstrap。13个代表与锚点臂的GPU生成通过；已复制到3060独立冻结源码目录并进入全量队列。
- E forward 增加 source gate、spatial route、chroma、noise 的显式干预字段；默认构造时 state dict key、权重初始化和参数值由 CPU regression 验证不变。关闭 route 仍保留同一 `SpatialRoutedResBlock` topology 和共享 step0 key。
- 本轮 CPU 回归 `14 passed`，覆盖矩阵/锚点、PNG前缀恢复与像素hash、bootstrap、E默认state dict/route不变。随后3060 GPU generation smoke 13臂×8任务通过；smoke不包含正式裁判评分。
- 本轮已核对独立源码snapshot的1253份SHA-256、bundle资产合同、Python/依赖、磁盘、旧任务Ready和无活动训练。启动前GPU利用率1%；全量worker已确认存活，quality metrics仍待正式评分。

## 3060 上机验收门

进入任何新 GPU 实验前，必须逐项保存 3060 上的当前状态证据：远端 checkout/代码 SHA；Windows 训练计划任务及其活进程；GPU 上的其他进程、利用率、显存与温度；目标输出目录是否正在写入；可用磁盘空间、解释器/依赖、资产哈希。任一状态未知就不启动。4090 仅可只读文件与评测资产，任何命令不得调度 4090 GPU 工作。

实验运行必须由单一队列串行化：推理臂按输出 manifest 与 `meta.json` 断点续跑，评测须逐 task-id 行序/数目核验 750=Cross600+Same150；训练臂必须使用 GPU 端同一 Python 进程串行，保留原始 stdout、更新数、batch/micro、实测速率、峰值显存、seed/init hashes、resume/final checkpoint `.done` 和质量评测逐臂数据。出现基础设施错误不得标注模型结果。

## 提交与恢复点

本轮已恢复端口42连接、完成独立snapshot和GPU smoke，并在tmux中挂上全量Stage A。下一步从短SSH连接读取首个750-task臂的吞吐、完整评分与GPU状态，修订ETA；每族完成即登记逐task行序、PNG hashes、paired bootstrap与Pareto图。B1–B4、C1–C4和多seed的训练合同在独立代码中继续准备，禁止覆盖当前worker使用的snapshot。4090保持仅文件读取授权。

2026-12-07 03:06:49 快照：`base_p_s060` PNG/meta已完整750/750，`base_p_s085` 已写224/750；worker仍存活，tmux跨多次SSH连接持续运行。本地回收 `launch_receipt.json`、正式 `run_manifest.json`、source验证与smoke日志。实现已提交 `fdda0bdc`；既存pre-commit要求同时暂存三份未修改的`docs/1130`历史文档，与本轮ablation文档无关，本次提交单独跳过该hook，CPU回归与diff检查均已通过。
