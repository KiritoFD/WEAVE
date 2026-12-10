# 项目整理、清理与收束记录

更新：2026-12-08，Asia/Shanghai。本文记录已完成的整理和实际删除；消融仍在双卡运行，B/C与核心三seed整体尚未验收。

## 权威入口与职责

| 内容 | 入口 | 边界 |
|---|---|---|
| 系统与导航 | [根README](../../README.md)、[文档首页](../README.md) | 主线为条件、传输和解码三阶段的选择性信息过滤；局部E起点贡献属于机制证据。 |
| 模型、方法与理论 | [模型](../model/README.md)、[方法](../method/README.md)、[架构](../architecture/README.md)、[理论](../theory/README.md) | E/P/Conditioning/Encoder/Decoder按稳定组件组织，Arch保留历史专题并标注状态。 |
| 当前复现 | [安装](../../INSTALL.md)、[资产](../reproduction/ASSET_MANIFEST.md)、[复现](../reproduction/README.md) | 旧INSTALL/REPRODUCE保留历史口径；依赖安装不等于完整资产或从零复训可用。 |
| 研究证据 | [消融计划](../ablation/plan.md)、[进度](../ablation/progress.md)、[指标](../ablation/metrics.md)、[结论](../ablation/conclusions.md) | raw/PNG/manifest/receipt与训练类型分列；配置、smoke、TRAINED和评分验收分别记载。 |
| 工程和部署 | [工程首页](README.md)、[部署与评测复现](../reproduction/EVALUATION.md)、[训练设施](TRAINING_INFRA.md) | 生产质量门与研究候选分列；硬件、batch、精度及计时范围明文记录。 |
| 中文成果 | [中文报告PDF](../presentation/CLEAVE_TECHNICAL_REPORT_CN.pdf)、[论文](../paper/README.md) | 实测指标、内容代价、协议与局限保留，山水展示只作限定证据。 |

四个主要导航入口已对齐。旧安装说明保存在[历史安装页](../archive/historical/setup/INSTALL_LEGACY.md)，根安装说明改用typed JSON入口和当前依赖合同。R6.3计划中的2026-12-04执行增补已与“完全没有运行记录”区分；所链接结果报告和raw在当前checkout缺失，不据计划中的快照声称全矩阵或生产验收。旧Final资产missing表增加当前资产清单覆盖提示，保留原审计证据。历史目录仅随 Git 提供部分子树；逐条引用的可用性以审计表为准，不笼统断言整个 `docs/archive/historical/` 缺失。

本轮限定审计36份正文、470个相对链接、20项历史实验和55个证据路径。缺失历史资料不伪造恢复文件，保留引用文字和原路径，并明确“当前checkout缺失”；[审计清单](data/project_closure_audit_20261208.json)及[缺失引用处理](data/historical_link_closure_20261208.json)可复核。该范围不代表已验证全仓所有历史报告或二进制资产。

## 活跃实现和兼容层

`src/`是新增活跃实现位置；根`train.py`为训练入口，`paths.py`继续定义根路径，根包shim保留。`exp/`和`tools/`中的历史研究原件及当前loader所依赖的钉住子包保留，禁止仅为目录整齐搬动它们。只读审计时src共136个Python文件，没有超过1500行的文件或超过10个直接.py的目录；本轮新增CPU导出、统计和清理设施后再次检查目标代码，不进行缺乏收益证据的全仓重构。

共享checkout内的训练、模型和山水应用在制改动继续保留；本轮不把未核验的并行修改混入消融发布。活动远端release使用冻结源码和配置，任何新接续均在独立目录部署。

## 实际清理

| 机器与类别 | 文件数 | 删除字节 | 实际内容 |
|---|---:|---:|---|
| 3060 pip缓存 | 997 | 2,926,704,118 | 无pip活动进程的下载/HTTP及wheel缓存，site-packages保留。 |
| 3060 pytest缓存 | 4 | 17,143 | 原工作目录的可再生缓存，实验评分不在其中。 |
| 3060已安装传输包 | 4 | 577,352,220 | B1/B2的tar及trained payload；安装receipt、解包成员和消费者已核。 |
| 本地重复成果副本 | 3 | 42,399,383 | 两份candidate.pptx和一份渲染PDF，与保留的正式成果已确认字节一致。 |

3060总计**1,005文件、3,504,073,481字节（3.26GiB）**，02:26:27实际完成；本地另回收40.44MiB。[清理脚本](../../src/infra/cleanup/clean_3060.ps1)默认dryrun，`-Execute`逐项删除明确清单；它复查绝对路径、非reparse、活动消费者、尺寸/mtime、安装回执及解包成员，并逐文件写receipt。

[3060清单](data/3060_cleanup_inventory_20261208.json)、[dryrun](data/3060_cleanup_dryrun_20261208.json)、[删除回执](data/3060_cleanup_receipt_20261208.jsonl)、[本地回执](data/local_duplicate_cleanup_20261208.json)均保留。删除期间仍有实验产物写入，盘空闲变化不能精确等同文件字节之和。3060完成时E/I/C盘空闲分别约407.3/41.2/48.0GiB；这次主要释放C盘pip缓存和E盘传输副本，I盘模型与科学缓存保留。

2026-12-09 仓库文档/资产收束：`docs/model/{e-core,p-core,decoder,conditioning}` 改为指向唯一组件合同，详细证据保留于 `docs/system/final/` 和各专题页；旧历史总账明确为快照。修正“整个 historical 子树不在 checkout”的过宽描述，逐链接缺项仍以 12-08 审计表为准。两份完全相同的旧演示副本只保留 Verified 版；移除 134 个 draw.io Electron/WebGPU 运行缓存文件（5,448,957 bytes），逐路径、长度、SHA256 与目录清单见[回收登记](data/generated_cache_retirement_20261209.json)，`aaai2027_v4/tmp_extract/` 及研究图源保留。历史清理逐文件计划与分类表改为可逆 gzip：66,379,628 bytes 原文归档为 2,559,847 bytes，逐项原/压缩 SHA 和 schema 见 [`asset_consolidation_20261209.json`](../archive/historical/operations/1130clean/data/asset_consolidation_20261209.json)。

4090按用户最新要求不做磁盘清理。本地1,436个缓存候选的批量删除被自动审批拒绝，工具只给出`blocked by policy`，未实际删除；不将这些候选计入已回收容量。

## 长消融与维护

11:40 复核本机 `ssh 3060`：SSH 配置解析为 `Administrator@127.0.0.1:42`，实际登录主机 `USER-20250629DN`、GPU UUID `GPU-e5246026-3194-ef25-6d57-b0d17d33c780`。四份新 seed43/44 release 安装回执、1259 文件源码清单、请求文件及传输包 SHA 均核对后，用[定向清理脚本](../../src/infra/cleanup/clean_3060_small_transfers.ps1)删除 4 个已解包 tar 和 1 个临时 payload zip，共 5 文件、1,153,297,854 字节（约 1.07 GiB）；[dry run](data/3060_small_e_cleanup_dryrun_20261208.jsonl)和[逐文件删除回执](data/3060_small_e_cleanup_receipt_20261208.jsonl)留存。权重、PNG、评分、seed42 原始证据包未删；清理后 seed43 B1 仍在生成，4090 P V4 仍在训练。

11:35 更新连接与接续：本机SSH别名 `3060` 指向 `Administrator@127.0.0.1:42`，实测主机/UUID正确。小batch seed42 B1/B2共70点、52,500条评分已回收CPU验收，原始证据包与明文指标见[结果表](../ablation/metrics_small_batch_e_seed42.md)。seed43 B1已生成运行，后续seed43 B2→seed44 B1→seed44 B2在独立release中依次等待；四组训练权重/裁判/源码已核，活动GPU任务串行。4090 E21/21已TRAINED，P V4首臂完成并经外部控制器复核后接续SWD-off，旧失败记录保留；P质量评分和三seed汇总仍未完成。

11:17 本机重新映射3060到SSH端口42，`ssh 3060` 已验证主机和GPU身份；小batch seed42 B1/B2队列均DONE，分别40/30份评分JSON与30000/22500张PNG，仍待逐任务验收。11:12的连接异常已结束，接续seed43/44前先回收与复核已有结果。

11:12 复核：4090 的 E21 已接续 P V4，P 首臂 `B3_full_seed42` 到 2800/3500，0/12 完成训练验收；V2/V3 的失败记录保留。V4 将六图 SWD 改为双图分块加权统计，需在报告中作为新训练合同分列。3060 的本地转发与 IPv6 SSH 当前不可用，不能从 02:49 旧快照推断其运行现状，也不重复启动。下段为 02:50 历史现场记录。

4090独立小batch队列仍串行E21→P12，E batch32/micro32/pixel4/2800，P batch64/micro16/3500，三seed42/43/44各自按相同新合同训练。至少保留4GiB空闲，两推理服务不发信号、不重启、不改配置。02:50现场E8/21 TRAINED，第9臂seed43 SWD-off运行，整卡空闲7390MiB；P尚未进入CUDA训练，训练状态以之后的巡检为准。

3060旧batch96的B1/B2 seed42已完成并回收验收，分别40/30个工作点、30,000/22,500条评分；旧数据与新batch32结果分列。新的小batchseed42已部署14个独立权重、70个完整Test750工作点：B1先8个生成进程全退出再8个评分，B2等B1DONE后6个生成→6个评分。02:49 B1真实worker1716生成首权重，B2专用tmux等待上游。独占`trained_gpu.lock`、任务完成门、源码/裁判SHA和全机Python空闲检查共同防止重复GPU启动；tmux和WSL interop计划任务使运行不依赖SSH连接。

完整目录、socket、日志与当前ETA见[消融进度](../ablation/progress.md)和[训练合同](../ablation/training_contract.md)。每小时维护继续回收已完成评分、核活跃进程/显存/磁盘/receipt，并部署下一组已训练权重；网络失败记录UNKNOWN，不能据单次连接失败重复启动。

## 仍需收尾

小batch三seed质量矩阵、P真实训练/评分、C1生产A0解码资产、C2/C3 source32接线与CUDA验收、C4匹配重训仍未完成。历史缺失报告与从零复训血缘仍按UNKNOWN/未核验保留。所有有效checkpoint、原图/参考图、裁判、活动科学缓存、PNG、逐任务JSON、manifest、日志、失败实验和演示来源JSON保留；本轮容量清理不作为全盘清理或整个研究目标完成的证明。
