# WEAVE 实验考古与资产处置台账

> 全量元数据快照：2026-11-30T04:07:43+08:00；磁盘与进程复核：2026-11-30T10:16+08:00。R4 续跑进程 PID 1962659 仍在运行，其代码、配置、manifest、输出和恢复点全部排除在清理范围外。

## 实验演进与结论

| 阶段 | 实验主题 | 证据入口 | 结果与结论 | 处置原则 |
|---|---|---|---|---|
| V5–V9 | ScoreDiff、N2C 与解码基线 | V6–V9 历史报告、metrics.csv | 建立 latent 编辑与 S10 评测基准；早期实验结果按各阶段评测协议解释。 | 最终基线/代表模型留存；输入与裁判缓存保留。 |
| V10–V14 | KDE score、检索目标、DINO 密度、GCL、DWT 与语义表征 | v10–v14 RESULTS | KDE恢复收益主要通用；检索方向不能当作分布梯度；DINO patch 语义强于局部 DWT。六种手工/score路线未成为生成主线。 | 保存关键反例和代表 checkpoint；同轨迹训练快照可裁剪。 |
| V15–V18 | FM 扩容、结构约束、去风格门与双流诊断 | V15–V18 RESULTS | 自配对生成能力不等于跨风格编辑；高源保留端源画派锁定明显。V17 P2_S4 13.33%，V18 自配对约18.67%。 | 训练端点及关键机制对照留存；paired pools/raw/measured 是证据。 |
| V19–V21 | PRISM-1、VGG/SWD solver、Core-SLF、1-shot 与 Stiefel Q32 | V19/V20/V21_RESULTS.md、MASTER_LEDGER | V19 PRISM-1 Cross600 44.33%；V20 D1 Core-SLF 64.00%；V21 1-shot 52.83%，内容与风格存在交换；Stiefel 将二阶 Gram 泄漏降至随机探针线。 | 代表模型与特征缓存留存；raw 与评测逐任务分数作论文证据。 |
| V22 | T矩阵、T4S同轨迹时长曲线与reference adapters | v22/PROGRESS.md | T4S step1200/1500 Top1=73.67%，3600=65.67%；T1–T5、T4L、E97/E99均为不同臂，不能按同名或目录合并。 | T4S至少保留1500峰值与3600末端；其他独立臂保留。 |
| V23–V26 | 内容保持、真参考One-shot、EditFlow与teacher lineage审计 | V23_RESULTS、V24_PROGRESS、V25_ABLATION_LEDGER、V26_RESULTS_SUMMARY | 修正监督锚点、教师配方及参考Value负迁移；V26早期F2=11%因教师方向反置作废。 | Teacher pairs 留历史复现；V25 train latent/reference features 可在路线冻结后清理。 |
| V27 | PRISM统一学生、Flow-PnP与Stage1/2诊断 | exp1123文档、runs/v27_mainline JSON | Euler 53.17%；四步时间格拟合52.50%；Q32起点55.17%；起点+空间时钟54.83%。真实端点小样本350步对照不证明大规模配对突破。 | Teacher/aligned/shuffled/sharp-bridge 代表图留；81个Mainline raw臂有measured，普通sweep可释放RGB/latent。 |
| V28 | A/B/C教师池、一致teacher与one-NFE学生传递 | v28/PROGRESS.md、学生results.json | V22_clean 1-NFE l100=58.67%；最终双seed 3500约58.5–58.67%；近端1/2步另达65.17/71.17%，属于推理精修结果。 | 每个独立teacher/seed的final保留；EMA中间点仅当同轨迹且结果已落盘才删。Pools完整保护。 |
| V29 | BigLittle P主干、Pool C、SWD/Gamma/continuous与solver | phase1_summary、arm_report、phase4_final_audit | 多臂3500常好于5000：P2b s100 71.17→66.83%、P3 72.67→67.17%、P4 75.50→70.83%。各P1/P2/P2b/P3/P4为不同臂；seed0/1应保报告选定的step3500。 | 不同臂终点/最佳点留存；仅过早评估快照可按逐文件清单删。 |
| V30–V31 | 强度分离/局部释放与EditFlow/NeutralBridge/RCSM | exp/v30、v31源码与measured | 已定位部分候选失效和结构/风格权衡，没有替代现役前沿的闭环证据。 | V30 20个raw臂有完整measured；V31 39臂有38个已测。留关键机制对照，普通sweep可清理。 |
| V32–V33 | Zero-DINO E/P、K8/Q32与Q64+语义控制诊断 | v32/v33报告与arm_report | V32 s085 C=.6010/S=.5266/Top1=62.33%。V33 Q64+增益未显著；32×32语义条件增加内容但没有同内容前沿收益，按门槛停止后续联合训练。 | V32/V33分别39/57个raw臂有测量；留E/P端点、wrong-id和核心对照，普通sweep可清；V32 CNX cache仍被主线用。 |
| V34–V35 | A3起点、44.54M Q32容量、P0–P9系统因果审计 | V34_FRONTIER_REPORT、V35_FINAL_REPORT | V35 Cross600 s100 Top1=69.67%、s150=91.17%；Same150 94.7–97.3%；matched-C四点ΔDINO-S均值+0.0157。P5步数曲线在3500 EMA达69%，至7000为63.5%。 | 部署权重、关键曲线点、raw/measured/calib/holdout证据全部留。 |
| V36–V37 | 开放域One-shot与同曝光续训 | V36/V37报告与OVERALL_REPORT | V37没有形成V36替代；Artist/Movement留出、人评及LPIPS有效性限制按阶段报告保留。 | 正式权重与留出证据留；与当前R4续跑隔离。 |

## 4090 runs 占用

`runs/` 的 inventory 合计 699.07 GiB（04:08 快照；10:16 再查 Workspace 有 304.83 GiB 可用）。结果图、measured 分数、cache 和模型权重混放；不得按 `vXX` 根目录整体删除。raw/cache 用途和逐臂评分见 [缓存台账](02_WEAVE_cache_provenance.md)。

| Run root | GiB | 文件 | 角色 |
|---|---:|---:|---|
| `v35_final` | 161.43 | 3,985 | 定型模型、P0–P9 raw/测量、holdout与校准 |
| `sparse16_cleave_16h` | 112.36 | 17,979 | 稀疏16实验臂与生成latent/测量 |
| `v27_mainline` | 51.61 | 5,069 | Stage 1/2模型、teacher输入、raw结果 |
| `v34_frontier` | 43.88 | 2,161 | A3与容量Pareto、独立holdout |
| `v33_semantic_control` | 35.00 | 1,715 | P0/P1/P2诊断及完整750评测 |
| `r4_recipe_tuning` | 31.10 | 729 | R4续跑父资产，活动实验保护区 |
| `v26` | 25.52 | 1,477 | 长时负结果与One-shot阶段资产 |
| `v31_editflow` | 25.38 | 1,175 | EditFlow/NeutralBridge结果 |
| `v25` | 25.38 | 56,165 | 大量png结果及reference特征/教师缓存 |
| `v23` | 24.81 | 58,845 | 渲染评测图与历史模型 |
| `v32_nodino` | 23.69 | 1,147 | Zero-DINO E/P训练/结构bank |
| `v24` | 22.75 | 19,641 | reference Value和teacher实验 |
| `v27` | 21.77 | 1,278 | 历史One-shot/编辑对照 |
| `v20` | 21.73 | 19,531 | PRISM-Pro/Core-SLF权重、缓存和输出 |
| `v22` | 18.71 | 42,413 | T4S及T矩阵实验、测量输出 |
| `v28_unified` | 12.41 | 987 | A/B/C pools、one-step学生与评估 |
| `v30_decoupled` | 11.89 | 597 | 中间强度/损失解耦实验 |
| `v19` | 10.25 | 4,168 | PRISM-1及solver输出 |
| `v18` | 8.85 | 406 | 训练与测试特征池cache |
| `v21` | 7.52 | 6,285 | Stiefel参考cache与评测输出 |
| `v29_biglittle` | 2.25 | 626 | BigLittle多臂训练与评测 |

## checkpoint 处置规则

- 一个 checkpoint 只有在明确同初始化、同随机种子、同配方的连续训练序列中，且保留的最终/峰值/末端恢复点与逐步指标齐备时，才能删。
- 不同消融臂、不同初始化、种子、监督池或 solver 的权重永远分开判断。模型快照以外的 `pairs.pt`、teacher、Pool、raw、latents、measured、holdout、calib 不纳入本次清理。
- V35 P5 4500/5500/7000 是过峰曲线的对照，不删；R4目录不动。

## 清理候选（提案，未执行）

当前只提名 **92 个同一训练轨迹中的中间 checkpoint**，分配块合计 **3.595 GiB**。这是明确、精确到文件的候选集，不包含缓存、raw、measured、pool、holdout、calibration、resume、pairs 或独立实验臂。

| 实验 | 删除候选 | 删除分配大小 | 保留策略 |
|---|---:|---:|---|
| V22 T4S 时长曲线 | 9 | 753.87 MiB | 保留 step1200/1500 峰值窗口、step3600 过峰端点及结果记录 |
| V27 统一学生与 Rollout | 6 | 327.46 MiB | 统一学生保留 s4000、resume、pairs、全部 preview/results；v1 保留 s500 最优点，v2 保留 s1500 最优点 |
| V28 学生 lineage | 34 | 1.346 GiB | 每个独立 lineage 保留 final、resume、latest EMA 和 results；只删更早 EMA |
| V29 BigLittle | 7 | 595.40 MiB | P1/P2 保留 s4000；P2b/P3/P4 保留最佳 s3500 和末端 s5000 |
| V33 语义控制 | 36 | 626.13 MiB | 六个独立臂各保留唯一已评测终点 s3500 与 `arm_report.json` |

候选点中有评测数字的，已写入逐文件 CSV 的 `metric_on_candidate` 和 `metric_sources` 字段。例如：

- V27 unified 的 l100 Top-1 随训练步从 s1000 `35.67%`、s2000 `48.33%`、s3000 `50.33%` 增至 s4000 `51.33%`；数值保留，权重只留 s4000。
- V27 v1 Rollout s1000 为 Top-1 `53.67%`、DINO-C `.6022`，s500 为 `55.83%`、`.6038`，因此只留 s500。
- V27 v2 Rollout s500/1000/1500 的 Top-1 为 `74.17% / 76.83% / 77.83%`，DINO-C 为 `.5489 / .5275 / .5197`；中间数值保留，只留 s1500。
- V29 P2b s2000/s3500/s5000 的 s100 Top-1 为 `62.17% / 71.17% / 66.83%`；P3 同三点为 `68.83% / 72.67% / 67.17%`；P4 为 `71.33% / 75.50% / 70.83%`。
- V33 中间点没有单独评测，所有报告过的 s100/s125 等指标都绑定唯一 s3500 终点；中间权重没有不可替代性。

逐文件提案：[checkpoint_cleanup_log.csv](data/checkpoint_cleanup_log.csv)。机器可执行清单：[checkpoint_cleanup_plan.json](data/checkpoint_cleanup_plan.json)。计划状态为 `PROPOSED_ONLY_NOT_EXECUTED`；截至本文件更新时间，实际删除数为 **0**。raw/cache/measured 逐文件处置另见 [cache_disposition.csv](data/cache_disposition.csv)，同样没有执行路径。

[preview_cleanup.py](scripts/preview_cleanup.py) 默认只读，逐项核对 inode、mtime、逻辑大小、分配块、硬链接数、文件类型和保护区。只有显式传入 `--execute --confirm-token DELETE_1130_CLEANUP` 且 92 项全部一致时才会删除；任何一项变化都会在删除前中止整批。脚本不做文件内容 hash。
