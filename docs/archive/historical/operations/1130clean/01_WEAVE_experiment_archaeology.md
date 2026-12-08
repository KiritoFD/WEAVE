# WEAVE 实验考古与资产处置台账

> 4090 盘前复核：2026-11-30 16:10 CST。`runs/` 实占 540.99 GiB；R4.1 当天副本含 49.95 GiB 训练/评测输出与 1.25 GiB smoke 评估，独立保留。此后进行过作用域明确的cache/PNG清理，也出现了旧raw批次误删事故；数量和性质分别见[执行记录及事故报告](README.md)。本页是历史盘前快照，不代表之后所有原始数据未改动。

## 实验演进与结论

| 阶段 | 实验主题 | 证据入口 | 结果与结论 | 处置原则 |
|---|---|---|---|---|
| 早期–V4 | Haar 子带、Style Memory、频域 ODE 与局部伪 GT | [早期 WEAVE 考古](../1111/weave/01_early_model_and_v4_v5.md) | 历史基线可重现；直接空间高频注入的 DINO-C 降到 .4043，推动从给旧模型加支路转向重做监督终点。旧 750 口径不可与 Cross600 横比。 | 留原始配置、历史结果与可加载基线；本轮未验证早期权重副本，不列清理。 |
| V5–V9 | ScoreDiff、N2C 与解码基线 | V6–V9 历史报告、metrics.csv | 建立 latent 编辑与 S10 评测基准；早期实验结果按各阶段评测协议解释。 | 最终基线/代表模型留存；输入与裁判缓存保留。 |
| V10–V14 | KDE score、检索目标、DINO 密度、GCL、DWT 与语义表征 | v10–v14 RESULTS | KDE恢复收益主要通用；检索方向不能当作分布梯度；DINO patch 语义强于局部 DWT。六种手工/score路线未成为生成主线。 | 保存关键反例和代表 checkpoint；同轨迹训练快照可裁剪。 |
| V15–V18 | FM 扩容、结构约束、去风格门与双流诊断 | V15–V18 RESULTS | 自配对生成能力不等于跨风格编辑；高源保留端源画派锁定明显。V17 P2_S4 13.33%，V18 自配对约18.67%。 | 训练端点及关键机制对照留存；paired pools/raw/measured 是证据。 |
| V19–V21 | PRISM-1、VGG/SWD solver、Core-SLF、1-shot 与 Stiefel Q32 | V19/V20/V21_RESULTS.md、MASTER_LEDGER | V19 PRISM-1 Cross600 44.33%；V20 D1 Core-SLF 64.00%；V21 1-shot 52.83%，内容与风格存在交换；Stiefel 将二阶 Gram 泄漏降至随机探针线。 | 代表模型与特征缓存留存；raw 与评测逐任务分数作论文证据。 |
| V22 | T矩阵、T4S同轨迹时长曲线与reference adapters | v22/PROGRESS.md | T4S step1200/1500 Top1=73.67%，3600=65.67%；T1–T5、T4L、E97/E99均为不同臂，不能按同名或目录合并。 | T4S至少保留1500峰值与3600末端；其他独立臂保留。 |
| V23–V26 | 内容保持、真参考One-shot、EditFlow与teacher lineage审计 | V23_RESULTS、V24_PROGRESS、V25_ABLATION_LEDGER、V26_RESULTS_SUMMARY | 修正监督锚点、教师配方及参考Value负迁移；V26早期F2=11%因教师方向反置作废。 | Teacher pairs 与 V25 P1/D6 teacher endpoints 留存或备份；V25 reference features 按路线状态另评。 |
| V27 | PRISM统一学生、Flow-PnP与Stage1/2诊断 | exp1123文档、runs/v27_mainline JSON | Euler 53.17%；四步时间格拟合52.50%；Q32起点55.17%；起点+空间时钟54.83%。350 步三臂 teacher / aligned / shuffled 的 Cross600 Top-1 为 36.67% / 49.00% / 50.67%，ER/Uki 为 15/240、2/240、0/240，不支持配对收益。全局 Rollout 的 500/1000/1500 步 Top-1 为 74.17% / 76.83% / 77.83%，DINO-C .5489 / .5275 / .5197；不能把风格提升当成内容也改善。`P2_Part_Glob` 日志仅到 400/1500，未找到终点评测。 | Teacher/aligned/shuffled/sharp-bridge与Stage2对照留；普通 sweep 保留 raw/measured，不按目录整体清。 |
| V28 | A/B/C教师池、一致teacher与one-NFE学生传递 | v28/PROGRESS.md、学生results.json | V22_clean 1-NFE l100=58.67%；最终双seed 3500约58.5–58.67%；近端1/2步另达65.17/71.17%，属于推理精修结果。 | 每个独立teacher/seed的final保留；EMA中间点仅当同轨迹且结果已落盘才删。Pools完整保护。 |
| V29 | BigLittle P主干、Pool C、SWD/Gamma/continuous与solver | phase1_summary、arm_report、phase4_final_audit | 多臂3500常好于5000：P2b s100 71.17→66.83%、P3 72.67→67.17%、P4 75.50→70.83%。各P1/P2/P2b/P3/P4为不同臂；seed0/1应保报告选定的step3500。 | 不同臂终点/最佳点留存；仅过早评估快照可按逐文件清单删。 |
| V30–V31 | 强度分离/局部释放与EditFlow/NeutralBridge/RCSM | exp/v30、v31源码与measured | 已定位部分候选失效和结构/风格权衡，没有替代现役前沿的闭环证据。 | V30 20个raw臂有measured；V31 40臂有39个测过。关键对照、measured与代表图留存；raw 是否可删逐臂审计，不按 sweep 标签整删。 |
| V32–V33 | Zero-DINO E/P、K8/Q32与Q64+语义控制诊断 | v32/v33报告与arm_report | V32 s085 C=.6010/S=.5266/Top1=62.33%。V33 Q64+增益未显著；32×32语义条件增加内容但没有同内容前沿收益，按门槛停止后续联合训练。 | V32 39个 raw 臂均匹配 measured；V33 57个 raw 臂/ measured，另有 765 个空 raw 目录不计输出。V32 CNX cache 仍被主线用；V33 features 是重建候选，决定关闭诊断后再删。 |
| V34–V35 | A3起点、44.54M Q32容量、P0–P9系统因果审计 | V34_FRONTIER_REPORT、V35_FINAL_REPORT | V35 Cross600 s100 Top1=69.67%、s150=91.17%；Same150 94.7–97.3%；matched-C四点ΔDINO-S均值+0.0157。P5步数曲线在3500 EMA达69%，至7000为63.5%。 | 部署权重、关键曲线点、raw/measured/calib/holdout证据全部留。 |
| V36–V37 | 开放域One-shot与同曝光续训 | V36/V37报告与OVERALL_REPORT | V37没有形成V36替代；Artist/Movement留出、人评及LPIPS有效性限制按阶段报告保留。 | 正式权重与留出证据留；与当前R4续跑隔离。 |

## 4090 runs 占用

2026-11-30 16:08复扫的WEAVE主工作树`runs/`盘前为540.99GiB；盘后移除60.04GiB分配块的PNG图库副本。另有一份较晚发现的132臂raw事故，不能被此前盘点和摘要误认为正常清理收益。4090当日独立R4副本约51.21GiB，旧continuation约10.62GiB；主树与运行副本不可混算。raw/measured/cache/模型不得按`vXX`根目录整体删除。详细事件和时点见[归档说明](README.md)。

| Run root | GiB | 文件 | 角色 |
|---|---:|---:|---|
| `v35_final` | 150.73 | 3,571 | 定型模型、P0–P9 raw/测量、holdout与校准；该盘点后有raw事故，见README事故记录 |
| `sparse16_cleave_16h` | 9.32 | 879 | 稀疏16 latents/measured；103.07 GiB raw 已删 |
| `v27_mainline` | 44.29 | 3,845 | Stage 1/2模型、teacher输入、raw结果 |
| `v34_frontier` | 35.78 | 1,819 | A3与容量Pareto、独立holdout |
| `v33_semantic_control` | 27.80 | 1,411 | P0/P1/P2诊断及完整750评测 |
| `r4_recipe_tuning` | 31.10 | 729 | R4续跑父资产，活动实验保护区 |
| `v26` | 25.52 | 1,477 | 长时负结果与One-shot阶段资产 |
| `v31_editflow` | 25.38 | 1,175 | EditFlow/NeutralBridge结果 |
| `v25` | 25.38 | 56,165 | 大量png、P1/D6 teacher endpoint latent与reference特征缓存 |
| `v23` | 24.81 | 58,845 | 渲染评测图与历史模型 |
| `v32_nodino` | 23.69 | 1,147 | Zero-DINO E/P训练/结构bank |
| `v24` | 22.75 | 19,641 | reference Value和teacher实验；11 个 sweep 臂共丢失 275 个 batch |
| `v27` | 21.77 | 1,278 | 历史One-shot/编辑对照 |
| `v20` | 21.73 | 19,531 | PRISM-Pro/Core-SLF权重、缓存和输出 |
| `v22` | 18.71 | 42,413 | T4S及T矩阵实验、测量输出 |
| `v28_unified` | 12.41 | 987 | A/B/C pools、one-step学生与评估 |
| `v30_decoupled` | 11.89 | 597 | 中间强度/损失解耦实验 |
| `v19` | 10.25 | 4,168 | PRISM-1及solver输出 |
| `v18` | 8.85 | 406 | 训练与测试特征池cache |
| `v21` | 7.52 | 6,285 | Stiefel参考cache与评测输出 |
| `v29_biglittle` | 2.25 | 626 | BigLittle多臂训练与评测 |

### 本次实际复核的旧 raw 决策

4090 主工作树盘前 `runs/` 为 **540.99 GiB**；图库清理后盘后 `raw` 仍是 **370.696 GiB / 14,847 files**，未触碰。raw 包括最终模型输出、校准、holdout、历史 sweep 与 R4 smoke，不是清理建议。受影响的 132 个旧 sweep 臂各留 5–10 个 batch，但全量图像/latent 无法恢复；measured 和 meta 仍可复核已记录指标。

| 实验族 | 仍保留的证据 | 受影响臂 | 主要评测结论 |
|---|---|---|---|
| V24 | M0、未受影响 anchor、完整 scored JSON | 11 臂 / 275 个 batch | 真参考 Value 与固定 latent/decoder 对照不同义；measured仍在。 |
| V26 | strict baseline、seed、训练轨迹和阶段终点 | 10 臂 / 250 个 batch | F2原方向反置，11%作废；measured仍在。 |
| V27 Mainline | teacher/aligned/shuffled/sharp bridge、D1/v2和wrong-target对照未触及 | 14 臂 / 1,224 个 batch | Dir1 v2 ER/Uki仅9/240、13/240。 |
| V30–V32 | 机制/负对照、E/P winners、Q32 controls和measured | 27 臂 / 513 个 batch | V30无全面前沿收益；V31/32呈结构/风格权衡。 |
| V33–V34 | argmax/CSLS、Y、时钟/CFG、D_merged和winner scores | 34 臂 / 646 个 batch | V33未显同内容前沿收益；V34/A3与容量曲线支持报告结论。 |
| V35 | Base、wrong-target、P3/P5/P7/P8/P9及decoder/teacher控制未触及 | 36 臂 / 414 个 batch | P5 s3500 EMA 69%，s7000为63.5%。 |

**原始输出损失：**132臂误删的精确 raw 路径分布在 V24 11、V26 10、V27 Mainline 14、V30 3、V31 15、V32 9、V33 16、V34 18、V35 36 臂，合计 3,322 个 batch。被删数据未找到备份。事后核验 99,000 条任务分数和 132 个 meta/measured；124 臂留 5 个 batch、4 臂留 6 个、4 臂留 10 个。详见[事故记录](03_disk_git_cleanup.md#旧-raw-误删除事件11-月-30-日约-13-41-cst)。

## checkpoint 处置规则

- 一个 checkpoint 只有在明确同初始化、同随机种子、同配方的连续训练序列中，且保留的最终/峰值/末端恢复点与逐步指标齐备时，才能删。
- 不同消融臂、不同初始化、种子、监督池或 solver 的权重永远分开判断。模型快照以外的 `pairs.pt`、teacher、Pool、raw、latents、measured、holdout、calib 不纳入本次清理。
- V35 P5 4500/5500/7000 是过峰曲线的对照，不删；R4目录不动。

## 中间 checkpoint 提案（未执行）

旧checkpoint审计提名92个同轨迹中间权重、累计3.595GiB，当时状态为**提案未执行**。该字段不代表当前文件仍全部存在；需与2026-11-30执行后的逐项记录核对。CSV记录各候选指标与推荐保留点；13项有候选数值、79项缺失，不跨协议比较。最终哪些权重未删除见`checkpoint_cleanup_log.csv`。

清理前本地工作副本修改了`preview_cleanup.py`，增加`--execute`拒绝门。该文件副本与高影响执行脚本均未随本归档提交；可读安全声明见 [README](README.md)。旧清单只供查阅；没有计算文件内容hash。

## 评测图库资产

V22（56 臂）、V23（78 臂）、V25（72 臂）各保存 750-task PNG，但远端 raw 已清，PNG 是该批实验唯一的全量展示结果。Z 盘冷备位于 `WEAVE/archives/4090_nonrebuildable_png_backup_20261130/`，**154,500 张 / 59.742 GiB**。删除远端图库前复核路径与长度、逐张 PNG 解码和尺寸，并抽 10 张与源件字节比较；现在 4090 副本已删除，Z 盘是保留的完整图库。[校验与执行记录](data/png_z_recheck_20261130.json) · [盘后记录](data/cleanup_execution_20261130.json)。V19/V20/V21/V24 仍有 raw 可从中导出，未纳入该批。

V22/V23/V25 PNG 用于人工审阅、比图和展示；`features.pt`/`eval.json` 只保裁判向量与数字。4090 副本已移除；审阅时从 Z 盘读取。图库不入 Git。
