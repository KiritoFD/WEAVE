# 4090 WEAVE 占用与清理决策表

盘点时间：2026-12-10 23:03 至 2026-12-11 00:04（北京时间）。本文件只记录只读空间盘点，不执行删除。全树最新样本约 **1.01 TB（939 GiB）**，同挂载 Workspace 尚有约 **997 GB** 可用；根目录和活动评测目录持续变化，一级目录样本来自数分钟内的分层读取，不能把瞬时差值解释为清理回收。

| 文件系统口径（00:04 +08） | 空间 |
|---|---:|
| Workspace NVMe 总量 | 3,779,302,944,768 B |
| Workspace NVMe 已用 / 可用 | 2,589,279,547,392 B / 996,671,995,904 B |
| WEAVE 根目录 `du -x` | 1,008,527,761,408 B |
| Workspace 中非 WEAVE 可见占用估算 | 约 1.58 TB（同窗 `df used - WEAVE du` 粗减；含目录块分配和统计口径差，不是其他项目逐目录精确账） |
| `/` overlay 可用 | 54,468,866,048 B，和 Workspace NVMe 是不同文件系统 |

## 一级目录占用

| 路径 | 实测占用 | 初步分类 | 决策 |
|---|---:|---|---|
| `archives/workspace_consolidated_20261210` | 511,361,490,944 B（476.2 GiB） | R63、R61、R4、P/E 消融、R5/P2A 等完整工作区快照 | 最大逐文件审核池；当前确认可删 0 B |
| `runs` | 315,184,828,416 B（293.5 GiB） | 模型权重、训练状态、cache、raw、全量评测图及指标 | 逐实验臂/消费者核对；当前确认可删 0 B |
| `exp/WEAVE_4090_24H_20261210` | 84,681,818,112 B（78.9 GiB，00:04 现场） | 24 小时消融队列与产物 | **活动目录，全部保护** |
| `_workspace_archive` | 78,405,537,792 B（73.0 GiB） | VAE 与旧 24h 工作区副本 | 逐文件来源/替代关系待审；不可按目录删除 |
| `backups` | 10,249,158,656 B（9.54 GiB） | R4 资产备份 | 保留，除非先验证独立备份闭包 |
| `datasets` | 8,366,391,296 B（7.79 GiB） | 训练与评测数据，含 junction/symlink 输入 | 必要输入保护 |
| `deliver` | 95,330,304 B | 部署权重与模型包 | 保留 |
| `docs` | 108,134,400 B | 研究文档与台账 | 保留 |
| 其余 `data/exp/src/tools/...` | 各自低于上述主项 | 协议、代码、元数据与小型产物 | 按具体依赖判断 |

合计空间最大的归档审查池是 `archives/workspace_consolidated_20261210` 与 `_workspace_archive`，共 **589,766,770,688 B（549.3 GiB）**。这些不是单纯重复备份，而是包含实验权重、逐步轨迹、状态、日志、配置、评测和原始图像的完整快照；目前未验证与现用树逐文件等价，因此**不可作为 549 GiB 可释放量**。

## runs 主要家族与数据组成

`runs` 目录统计为 80,213 个文件、314,994,395,562 B 逻辑大小。分类仅按路径/文件名，重叠语义不代表互斥类别或可删量。

| 实验家族 | 占用 | 内容与留存判断 |
|---|---:|---|
| `v35_final` | 161,842,515,968 B（151 GiB） | 生产主线；含 raw、calibration、holdout、measured、P1 checkpoint。整体保护 |
| `r5_scratch_search` | 18,543,132,672 B（17.3 GiB） | 用户冻结的旧 R5 scratch 谱系；与 R5-WikiArt 新域适配区分，保护 |
| `r4_recipe_tuning` | 17,356,382,208 B（16.2 GiB） | 10 个 P 臂及 E 臂权重、完整恢复状态和评测记录；20 个 step 200/400 周期 resume（16,039,159,280 B）已于 12/09 删除，不得重复计入。其余末态/online/tail-SWA/full-state 不是可互换副本，目前新增确认可删 0 B |
| `v28_unified` | 11,886,923,776 B（11.1 GiB） | pool、students、measured 与独有研究记录。34 个周期 EMA 已在既有 receipt 登记删除；不可据此扩大到全家族 |
| `sparse16_cleave_16h` | 10,009,169,920 B（9.32 GiB） | latents、measured 与轨迹，需按复测用途逐项审查 |
| `v24` | 9,102,147,584 B（8.48 GiB） | 25 组完整 Test750 PNG 约 8.08 GB，cache 约 0.72 GB；图库对应不同强度/对照，未证明重复 |
| `v20` | 8,005,664,768 B（7.46 GiB） | 25 组 Test750 PNG 约 7.45 GB，含 Pareto/失败对照；保留为视觉证据 |
| `v25` | 5,211,910,144 B（4.85 GiB） | cache 3.73 GB、训练 latent 0.58 GB、measured 0.50 GB；cache 消费者和重建闭包未完整确认 |
| `v34_frontier` | 5,329,997,824 B（4.96 GiB） | frontier/holdout 输出与模型，独有工作点待评估 |
| `v27_mainline` | 5,632,507,904 B（5.25 GiB） | 主线运行与 cache，需按结果和父点依赖审查 |
| `v21` | 3,171,524,608 B（2.95 GiB） | 8 组 Test750 PNG 约 2.44 GB；独立工作点 |
| `adaptation_20261209` | 3,290,267,648 B（3.06 GiB） | R5/P2A 新域交付图、特征和指标；**冻结保护** |

### 可复用结果与 raw 的差别

- `runs/v35_final/raw` 为 **145,328,053,293 B（135.3 GiB）**，2,046 个 batch、242 个实验臂，每臂 manifest 指向 750 tasks；各臂均有 `measured/eval.json`、`features.pt` 和 summary，但没有等价的逐任务 PNG gallery。raw batch 同时承载 RGB、task IDs 和 `z_final`。指标 JSON 只能保留数值，不能重建逐任务图像或 latent。因此目前 V35 raw **确认可删 0 B**；只有逐臂证明 PNG 替代、latent 消费者和评测复核闭包之后，才可估计非关键臂的选择性压缩量。
- V35 其他主要部分：`calib` 约 9.89 GB，`holdout` 约 2.46 GB，`measured` 约 1.44 GB，`p1` checkpoint 约 1.07 GB。它们分别承载协议/校准/泛化/模型证据，均不按体积裁剪。
- V20/V24/V21/V19 分别约有 25/25/8/5 个完整 750 图像组，图库共约 19.4 GB。现有评测记录较小，但非最优臂图像对可视复核与失败审计仍有价值；没有做跨臂全量哈希去重。若各家族选择只留2组，按V19保留2/5、V20保留2/25、V21保留2/8、V24保留2/25计算，最多涉及约 **16.98 GB** 图片；这会永久去掉其他臂的逐任务视觉证据，属于有损选择，不是安全可删估算。
- 按名称/类别扫描 runs 未发现 `.tmp`、`.part`、`.stage1-part` 暂存文件。

## 归档快照审核池明细

| 快照 | 占用 | 状态/风险 |
|---|---:|---|
| `archives/.../WEAVE_r63_online_20261204` | 108,517,572,608 B（101.1 GiB） | 含密集 online EMA 轨迹、queue/run plans/logs；时间点和优选 checkpoint 身份不可由步数推断，保留 |
| R6.1 `b128/e96` | 92,572,323,840 B（86.2 GiB） | 含 `.matrix.lock`、queue state、P111 resumes 与 checkpoint curve；活动/终态身份仍须查，不删除 |
| R6.1 `e101 resume` | 71,780,319,232 B（66.9 GiB） | 含 E 序列恢复、状态与日志；指向另一快照的 symlink，须先解明 lineage |
| R4 day snapshot | 55,376,863,232 B（51.6 GiB） | 与当前 R4 runs 同名家族不证明内容等价 |
| P V4 small-batch | 54,195,625,984 B（50.5 GiB） | 来源 manifest 显示代码覆盖层相似，但约 54.18 GB run 输出独立 |
| R5 clone | 41,710,055,424 B（38.8 GiB） | 含适配 run 与环境，R5 谱系保护 |
| E small-batch | 27,230,285,824 B（25.4 GiB） | 代码与 parent 版本高度相同，run 输出独立，不可按源码去重推断结果冗余 |
| P2A clone | 14,888,615,936 B（13.9 GiB） | 新域结果包未完整本地验收，保护 |
| R4 continuation | 11,399,168,000 B（10.6 GiB） | 包含状态、日志和结果；待逐项 lineage 核对 |
| `_workspace_archive/WEAVE_VAE` | 51,180,990,464 B（47.7 GiB） | 含模型、VAE评测、HF缓存和交付图；依赖未梳理 |
| `_workspace_archive/WEAVE_24H` | 26,168,168,448 B（24.4 GiB） | 旧队列副本，当前活动 checkout 在 `exp/WEAVE_4090_24H_20261210`；旧副本需逐文件 identity 检查 |

六个 paired/small-batch 快照在源码层有大量相同相对路径/哈希，但各自 overlay 与 27–54 GB 运行输出不同；源码重复只支持未来审查，不支持移除快照中的训练产物。快照里还存在队列锁、checkpoint curve、E serial recovery、trial logs 和 symlink，所以整目录不可当作单纯 backup clone 清理。

## 释放量分层结论

### 按用户新贴方案过滤规则的只读 dry-run

对方案中指定的 9 个归档快照做了文件级模拟，规则按 basename 包含 `resume`/`optimizer`/`step_` 排除；保留 `.json/.csv/.md/.yaml/.yml/.log/.txt`，以及文件名含 `final/ema/best/decoder` 的 `.pt/.pth/.ckpt/.safetensors`。结果如下。该规则只模拟命名/后缀，不验证“文件是否为过程废料”，因此估算删量不能作为安全释放量。

| 目标快照 | 总大小 | 规则留底 | 规则会排除 | 关键问题 |
|---|---:|---:|---:|---|
| R63 online | 108.48 GB | 0.224 GB | 108.26 GB | 排除约70.66 GB在线逐步权重轨迹和37.50 GB其他.pt；step快照可能是早停/EMA研究证据 |
| R61 b128/e96 | 94.17 GB | 0.063 GB | 94.10 GB | 排除79.22 GB .pt与14.87 GB名称命中resume；含P111完整恢复点、checkpoint曲线、锁/queue state |
| R61 e101 resume | 71.77 GB | 0.167 GB | 71.60 GB | 留下评测JSON，却会丢60.49 GB其他.pt及11.10 GB恢复文件；快照内还有指向 sibling 的symlink |
| R4 day | 55.37 GB | 8.77 GB | 46.60 GB | 留末态权重和json，但排除完整resume与约21.42 GB评测raw batch；不能称保留全部证据 |
| P V4 small-batch | 54.19 GB | 0.001 GB | 54.19 GB | 基本只留配置JSON，删除约38.49 GB final_resume和15.70 GB其他权重 |
| E small-batch | 27.22 GB | 0.002 GB | 27.22 GB | `resume_final.pt`命中`resume`排除规则，几乎所有权重/训练状态都会被删 |
| R4 continuation | 11.40 GB | 0.508 GB | 10.89 GB | 过滤掉恢复状态和4.99 GB raw评测tensor，当前保存metrics仍不足以复现图片 |
| VAE snapshot | 53.70 GB | 2.965 GB | 50.73 GB | 排除12.05 GB resume，也排除模型、HF referee/权重、latent训练数据、图片和缓存；留底JSON不构成可运行闭包 |
| 旧 24H snapshot | 26.14 GB | 0.367 GB | 25.78 GB | 过滤规则会删除resume、20.14 GB轨迹/过程权重和PNG；旧snapshot与当前活动队列不可仅按目录名视为可替代 |
| **合计** | **500.43 GB** | **13.34 GB** | **487.10 GB** | 这是错误/不完整留底规则的过滤算术，不是推荐执行量；可能丢模型、数据、证据与恢复状态 |

特别风险：快照内部有大量symlink，`rsync -aR`默认复制链接本身，不会把完整目标内容留到 `archives_slim`；随后删除快照会留下悬空链接。R63 的 `step_*.pt`、R61/R4/VAE 的 full-state/checkpoint、raw评测tensor都被简单 basename规则误判。故该 487.10 GB 不能写成可安全回收；当前 confirmed safe deletion 仍是 **0 B**。

### 按实验轨迹筛选后的第二种估算（仍须接受证据损失）

只比较 named training trajectory 文件夹内每个训练臂的 step tensor：保留每个臂最大 step 的 checkpoint，移除同一臂其余较小 step。该口径比简单删除所有 `step_*.pt` 窄，但仍会丢掉密集 EMA/online 轨迹，故属于科研证据删减，不能自动执行。

| 快照 | 训练臂数 | 轨迹总量 | 只留每臂末 step | 算术差额 | 主要代价 |
|---|---:|---:|---:|---:|---|
| R63 | 18 | 70,663,248,296 B | 2,272,237,068 B | **68,391,011,228 B（63.74 GiB）** | 每100 step 的 online/EMA 轨迹用于训练动力学、早停和失败重审；最后一步不保留中间曲线 |
| R61 b128/e96 | 8 个 P step-folder | 47,756,884,962 B | 2,851,223,408 B | **44,905,661,554 B（41.82 GiB）** | `P111` 有 checkpoint-curve/lock/queue state，步骤点本身即研究对象；另外 `P256_dense100_stepfiles` 两个均为测试曲线点 |
| R61 e101 resume | symlink 目标 | 未在本轮解析目标测量 | 未知 | 未知 | 快照中的子树为 symlink，本轮没有跟随；不能按文件名或链接字节估算 |

上述R63/R61算术差额合计约 **113.30 GB（105.52 GiB）**，是“每臂只留末step”造成的轨迹损失上限，不是无损容量。它与上一节按附件 rsync include/exclude 规则的487.10 GB过滤量不可相加：两者针对同一批文件且删除规则互相重叠。

| 类别 | 量 | 决策 |
|---|---:|---|
| 已完成历史释放（不是当前待删空间） | 4090 既有 75 项 resume/smoke 约42.42 GB，及 V28 34 个 EMA 1.44 GB | 仅作历史回执；这些路径已删，不能再次计入本次候选 |
| 当前已证实可删除 | **0 B** | 本次只读清查未新增发现有完整替代证据、非活动且消费者确认的 4090 文件 |
| 已完成旧清理 | R4 step 200/400 周期 resume，20项/16,039,159,280 B | **12/09 已删**，当前原路径0项，不能重复计入可删量 |
| 已完成旧清理 | R5 同步 receipt 的 14 个重复 `resume.pt`/13,986,596,508 B，V28 34 个中间 EMA/1,444,896,698 B | 原路径均不存在，属于历史回执，不是当前候选；R5 当前 10 个 `final_resume` 路径未找到，故其替代闭包存在缺口，R5 仍冻结保护 |
| R4 有损取舍量 | 每个 P 臂的 `final_resume` 约891 MB，共10臂 | 若10个P臂只留1份完整恢复点，可涉及另外9份约 **8,019,481,590 B（7.47 GiB）**；若每臂保留2份，可涉及额外8份约 **7,128,428,080 B（6.64 GiB）**。这些是完整恢复包，删除会失去相应臂的optimizer/RNG续训能力；未经用户决定不删 |
| 审核池，不等于可删 | 归档快照约549.3 GiB；V35 raw 135.3 GiB；历史多臂评测图约19.4 GB | 对齐每个 checkpoint/raw/task 到完整替代与真实 consumer 后，才能给出有界可回收量 |
| 需要明确接受损失的可选动作 | 仅已计量的 V19/V20/V21/V24 图片组各保留2组，算术约 **16.98 GB** | 会删非最优、失败或有独立条件的逐任务视觉证据；保留名单未审定，不是安全可释放量 |
| 保护范围 | active 24h eval 目录、R5/P2A、V35 Production/数据/backup、ShanShui、R6.1/R63轨迹/状态未知快照 | 不进入当前清理候选 |

### 活动状态

最后现场读数为 2026-12-11 00:04（北京时间）：`weave_eval_12h` 存在，P04 attempt4 正在评分，PID 3470231/3470376 使用 CUDA 0，显存约 18,123/24,564 MiB，GPU 利用率 100%；活动目录约 84.68 GB。读取期间队列状态推进、目录继续写入。**`exp/WEAVE_4090_24H_20261210` 和其锁、manifest、输出都不动。** ShanShui CLPD 下载进程也在运行，独立项目保护。

## 方案执行预检结论

附件方案中的正则过滤不能直接执行。只保留 `*.json/*.csv/*.md/*.yaml/*.log` 与带 `final/ema/best/decoder` 文件名的权重，会漏掉 `.jsonl`、脚本、SVG/HTML、NPY、PNG、数据清单和 symlink 目标；同时会把 R63/R61 的 online 轨迹、P111 checkpoint curve、raw eval batches、VAE 依赖和完整恢复点误判为“过程文件”。九个目标快照合计约 502.43 GB 的文件筛选 dry-run 只保留约 13.06 GB，结果与“保留所有结果、日志和终态权重”相矛盾，不能作为执行计划。

当前发现的活动依赖包括：

- `exp/WEAVE_4090_24H_20261210/eval_cache` 和 `assets_manifest.json` 指向 `_workspace_archive/WEAVE_24H_20261210`。
- 活动代码 `code/runs/weave24h` 指向旧 24H 快照，`code/eval_cache/hf` 指向 `WEAVE_VAE/eval_cache/hf`，`pseudo_gt_24h/csd_proto.pt` 指向 VAE 快照。队列脚本还引用 E/P small-batch 释放快照。
- R61 b128/e96 有 `.matrix.lock`、queue state、P111 full resumes 和 checkpoint curves；R61 e101 含无法解析的 symlink；R4/P small-batch 快照包含 live data/deliver/runs 链接；R63 轨迹包含 online step 序列与 queue/run plans。

因此本次只读预检确认：**整目录抽离、按文件名过滤删除和先删原目录再保留 slim 目录均禁止执行，确认安全释放量仍为 0 B。** 若要实施 500 GB 级回收，必须先完成 P0/P1 冷备闭包，把源码、配置、全量记录、symlink 目标、终态权重、训练池和评测图/latent 写入独立可解包归档并逐文件验收；当前本机 G: 可用空间约 117 GB，不能容纳方案要求的数百 GB 闭包。

## 后续可执行审计顺序

1. 先解决 `archives/workspace_consolidated_20261210` 每个快照的 run/checkpoint/caches/数据身份映射；将真正同内容且无活性 consumer 的重复文件按文件级形成候选清单。不要先移除 symlink/junction 或快照根目录。
2. R4 若有新候选，仅基于当前现存末态与一两个复测点、保留 resume/online/tail-SWA/RNG 需求及全套结果记录逐实验臂判定；step 200/400 的旧20点已删除，候选表不能重复计数。
3. V35 raw 若考虑压缩，先证明对应 arm 的逐任务 PNG 和 z_final 替代闭包、所有老 reader 兼容、已有评分可复现，且评测/校准/holdout 协议逐臂映射完整；任何 raw arm 被测量脚本直接依赖时不可先删除。
4. 方案声称可释放约500–600 GB，但其留底过滤会丢失轨迹/恢复权重、raw评测图和重建资产，且symlink目标不会随`rsync -aR`复制。要安全达到该数字，须先逐快照比较内容哈希、去向及现役引用，按真正独有文件/恢复合同制定保留清单；当前不能承诺500 GB。
5. 历史图库按每族只保留两组约17 GB也是有损方案；若要保留完整非最优与失败视觉证据，其回收空间为0。本轮按用户所需提供决策依据，不执行抽离、压缩或删除。

**本轮无删除、无转码、无备份移动。** R5/P2A、正在进行的 24h 评分、V35 生产 raw 与归档 snapshot 均未变更。历史 R5 receipt 所列替代 `final_resume` 目前有10个路径缺失；本只读盘点未追溯其迁移/归档目标，不能宣称R5恢复闭包当前完整。
