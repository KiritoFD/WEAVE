# 项目整理、清理与收束记录

## 2026-12-14 HELIOS 最终交付收束

本节是当前实测状态。下方 2026-12-13 内容保留为当日快照，不能覆盖本节记录。

| 项目 | 实测或验证结果 |
|---|---|
| 唯一现役路线与训练合同 | E00 `08ee4406…` + P11 `5a175f4e…`。随机初始化请求为 `configs/helios/e_core_scratch.json` 与 `p_core_scratch.json`，分别 2,800/3,500 updates；恢复无需历史 optimizer/EMA/resume。最终配方见[训练合同](../training/V35_PRODUCTION.md)。 |
| 空目录 scratch 检查 | 最终归档解包到独立空目录后，E/P `python train.py --config … --check` 均通过，路径与固定训练资产均解析到恢复目录或其 runtime 下载缓存；检查不等于正式训练。 |
| 随机初始化单步 smoke | E、P 各一步 CPU 更新通过；记录 latent/pixel loss `.3701/.2055`、P pseudo-Huber/style `1.2835/.1212`，回执 `.work/helios_final_delivery_20261214/random_init_cpu_smokes.json`。未跑 CUDA 训练 smoke、全量训练或质量评测。 |
| 最终包推理 | 最终 ZIP 的独立恢复副本上，RTX 4070 Laptop GPU 单图 E-only λ=.30 与 E→A3→P11 s=1.25 均成功，输出 finite 512×512 RGB；P 用 K1/2B 六步，两个命令和逐权重 SHA 回执在 `.work/helios_final_delivery_20261214/final_e_inference.json` 与 `final_p_inference.json`。这不是 Test750 质量分。 |
| L 盘最终 standalone 包 | 原私有备份路径 `WEAVE_BOOTSTRAP_20261211/WEAVE_HELIOS_FINAL.zip` 已被新版替换；`4,434,568,828 B`，SHA256 `8d360215316bfb957e272506cbc853d03078ff29b84e03ba5ea04958b5fbfb6c`，sidecar 同值。归档源提交 `960ad6b15de5abc8601caec4af08c92232cd5574`，8,823 ZIP entries，展开 `4,818,810,351 B`；包 manifest 8,822 个文件、`4,816,864,174 B`。低于 50 GB 上限。 |
| 图像/模型闭包 | 含有序 4,400 fit + 300 holdout 行、SHA 去重 4,996 张实际训练/评测图像、150 Test750 source、150 reference 映射及最终 E00/P11/A0/S10B、监督/条件/裁判闭包；未包含 10,545 张完整 WikiArt。reference 仅 29/150 与冻结 JPEG SHA 相同，121 张当前 RGB 漂移与冻结 feature 身份分开记录。 |
| 自举与测试 | 空目录恢复后 `verify_package.py` 为 `PACKAGE_OK`；ConvNeXt/VGG runtime 下载共 `667,853,102 B` 且 SHA 校验成功；文档/路径测试 11 passed，HELIOS inference 测试 6 passed。实际恢复命令见[standalone 指南](../training/STANDALONE_BACKUP.md)。 |
| 本机 L 盘临时清理 | 删除本轮 staging、两份独立恢复目录及旧输入 restore 共 `35,309` 文件 / `21,282,996,645 B` logical；L 盘空闲从 `283,018,645,504 B` 增至 `304,377,630,720 B`（实测增量 `21,358,985,216 B`）。清理回执 `.work/helios_final_delivery_20261214/l_temporary_cleanup.json`。 |
| 本机 G 盘整理 | 删除 1 GiB CrystalDiskMark 临时文件、两份经 SHA/字节验证的重复 VGG/Base64 文件、130 个重复渲染/PDF 文件、441 个恢复包内可重建 `.pyc` 和 50 MiB 带宽测试文件；logical 合计 `1,826,201,415 B`。G 盘空闲首测 `77,994,913,792 B`，末测 `79,808,983,040 B`；并发分配变化按逐批回执分别记录。回执 `.work/helios_final_delivery_20261214/g_drive_cleanup_receipt.json`、`g_duplicate_cleanup_receipt.json`、`g_bwtest_cleanup_receipt.json`。 |
| 4090 退役批次 | 逐文件回执合计 `609,630,855,619 B` logical、估算 allocated `610,629,152,768 B`，483,591 files、1,147 symlinks；最终 `runs/` 为 `32,506,496,494 B` logical，24H 目录由约 423.42 GB 降到 `1,715,154,019 B`。最终卷空闲实测 `1,774,848,770,048 B`。回执已取回 `.work/helios_final_delivery_20261214/remote_receipts/`。 |
| 3060:42 清理 | 已核验主机 `USER-20250629DN` / GPU UUID `GPU-e5246026-3194-ef25-6d57-b0d17d33c780`。I 盘按回执退役 6 个可由留存 ONNX 重建的旧 TensorRT engine 与 35 个源码配对 `.pyc`，共 `538,478,593 B` logical；I 盘可用由 `230,406,336,512 B` 增至最后实测 `230,944,874,496 B`，期间差额按回执区分。逐文件回执在 `.work/helios_final_delivery_20261214/remote_receipts_3060/`。 |
| 3060 保护项 | 仍运行的模型文件传输进程及其 `runs/bundle_P00` 目标未触碰；V16 未转换 raw arm、V18/V32 资产、ONNX 与 TRT 基准报告保留。F 盘 `cold_storage`、备份和其他项目未动；F 盘可用最后实测 `136,069,238,784 B`。 |
| 4090 与其他大项保护 | ShanShui 活动数据/流程未触碰；`runs/` 剩余主体含 ShanShui、V18 训练闭包和适配数据，24H 剩余为研究记录/配置与可下载评测缓存。独立 `WEAVE_VAE` 约 51 GB 归档未动。 |
| 仓库状态 | `icme2027/` 未修改；没有公开推送。最终归档保留在本机私有 L 盘。 |

最终交付逐项回执（包替换、空目录恢复、自举下载、推理、清理）位于本机忽略目录 `.work/helios_final_delivery_20261214/`。

## 2026-12-13 HELIOS 最终收束执行结果（历史快照）

本节只描述 2026-12-13 当日状态；2026-12-08 快照和后续维护日志同为历史记录，不能覆盖上方最终状态。

| 项目 | 实测或验证结果 |
|---|---|
| 唯一现役路线 | V35 派生 HELIOS，E00 `08ee4406…` + P11 `5a175f4e…`。本地 E00 推理 EMA 与 E/Z 保留副本已核 SHA；P11 精确提交权重在 E/Z 备份已核 SHA。旧 C2/P8 部署包身份不同，不作替代。 |
| 完整恢复状态 | 两个采纳模型均未找到匹配的完整历史 resume。E 的 R5 all-SWD-off resume 与采纳配方不兼容；P11 原训练 `resume_interval_updates=0`。不伪造 optimizer/RNG，改用 EMA 热启动。 |
| E 热启动 | `configs/helios/e_core_warmstart.json --check` 为 READY。CPU 一步真实训练通过，保存并重载含 G/D 模型、两组 optimizer、sampler、RNG 的 full resume，144,356,022 B，SHA `a620473a…`。回执 `work/helios_e00_smoke/receipt.json`。 |
| P 热启动 | 完整请求 `configs/helios/p_core_warmstart.json` 使用 P11 64/32 完整配方；热启动 smoke 使用独立 `configs/helios/p_core_cpu_smoke.json`，batch20/micro4 以满足 Pool C paired sampler。一步 CPU 更新、full resume 写出和重载通过，534,647,989 B，SHA `b20e8949…`；回执 `configs/helios/p_core_warmstart_cpu_smoke_receipt.json`。 |
| 推理入口 | 新增独立 `deploy/helios/` E-only 与 E→A3→P11 I09/K1/2B/S10B 路径。4070 单图 CUDA smoke 两条路线均输出有限 512×512 RGB；这不是 Test750 质量验收。私有回执位于 `archives/post_submission_20261213_061100/receipts/`。 |
| V18 cache | `scripts/maintenance/v18_cache.py` 有 build/smoke 入口。隔离 CPU 2 行训练 latent→C64/Y64 smoke 通过，C64 max abs 0.00391，Y64 0.00146。完整 4,400 行+Test750 CUDA build 未运行；Test750 对照中 C64 通过，DINO16 超出容差，保持 `SMOKE_PENDING`。 |
| V32/CNX 与 Pool C | 93,538,335 B 精确条件包通过对照；E/P/Test750 loader 字段一致，Q32 样本误差 max abs 0.001953125，A3 重建 max abs 小于 2e-7。P11 Pool C 从 463,970,065 B 精简至 39,957,731 B，节省 91.39%，y16 转换逐元素相等。 |
| 论文指标 | 原 531 行历史 CSV 字节保持，幂等追加 4 行 E00 与 8 行 HELIOS Cross600 结果。P11 s=.90 All750 BSS 重算为 0.6733777；BSS 保持在按 Cross600/Same150 加权的 All750 JSON，不混入 Cross600-only CSV。冻结 `icme2027/` 无差异。 |
| 评测边界 | 两份 750 任务表逐字节一致：600 Cross600、150 Same150。参考图当前只 29/150 匹配旧文件哈希，121/150 漂移；评分实际使用冻结特征缓存，禁止把新参考图伪称原裁判。 |
| 文档与工程 | 唯一训练配方为 `docs/training/V35_PRODUCTION.md`；原始 171 份 tracked Markdown 基线已分类，新增 V0–V26 历史退役页后当前 172/172 份均在[分类矩阵](../archive/document_disposition_20261213.csv)中有唯一 disposition。`e_core.py` 1479 行，`p_core.py` 1480 行；README 入口已指向 HELIOS。 |

### 实际空间变化

| 主机/卷 | 启动空闲 | 收束后空闲 | 空闲变化 | 已归因删除 |
|---|---:|---:|---:|---:|
| 4090 `/root/Workspace` NVMe | 511,361,232,896 B | 最后成功实测 1,164,960,174,080 B | +653,598,941,184 B | 归档 7 批删除 412,975,612,605 B logical，按 inode 估算释放 411,390,189,568 B；`runs/` 13 个批次删除 208,491,782,508 B logical / 208,499,376,128 B allocated。最后成功 SSH 前已完成更多批次，后续 SSH 超时，无法给更近的当前卷空闲和 runs `du` 实测。归档和运行批次逐路径回执在远端 `/tmp/weave_4090_runs_*_receipt.json` 及忽略目录 `.work/weave_consolidation_20261213/4090_archive_batches/`。 |
| 3060 I: | 211,932,893,184 B | 230,406,336,512 B | +18,473,443,328 B | 逐批有回执逻辑删除 18,521,870,457 B / 5,808 files，含 V16/V21/V6/V22/V34/V35/V36/V37、旧部署 E/P 权重、已完成部署 raw shards 和整图库；旧 V18/V32 现行 cache 仍保留。 |
| 3060 F: | 113,418,616,832 B | 136,069,238,784 B | +22,650,621,952 B | 有回执逻辑删除 22,261,267,250 B / 5,038 files，含 P0–P4 distillation 权重、smoke、旧部署 E/P 权重和 TRT canary。另有 7 个 379,254,020 B TRT 文件在并发清理间隔内消失，非本执行者删除且无回执，不计入归因；F 空闲变化与归因差额包含该未归因删除及并发分配。 |

4090 启动时 `archives/workspace_consolidated_20261210` 为 511,361,232,896 B，最后实测 99,971,043,328 B；`runs/` 启动时 315,184,828,416 B，最后实测 114,569,023,488 B，随后继续按回执删除，当前树大小因 SSH 超时未能复核。卷空闲增量高于已归因 inode 回收，I/F 空闲值也受并发项目写入影响；分开报告卷变化和逐批 receipt，不把所有自由空间增量归因到本任务。

当前明确保护的大目录/依赖包括：4090 `exp/WEAVE_4090_24H_20261210` 423,423,516,672 B（含已完成研究记录及最终 P11 来源，按需清理拆解）、本地 V18 1,426,688,822 B latent/structure cache、V32 1,101,876,204 B旧布局 cache（仅在最终 compact loader 配置验证后可删；历史工具仍读旧路径）、E00 teacher targets 491,649,830 B、Test750 DINO16 cache parity 未通过的限制。3060 I:保留 V18 1,844,529,309 B cache 和 V32 1,101,876,204 B旧布局资产，直到训练闭包和历史消费者边界完成验证。P111 formal R6.1 状态仍冲突为 RUNNING/step2000 且带旧锁，完整 resume 保留并列为 BLOCKED，不按已完成路线清除。

### 验收与回执

- 指定核心和新增专项测试最终为 49 passed、1 skipped；另一轮文档/训练/性能专项为 44 passed、1 skipped。绝对路径护栏 3/3 通过，历史例外仅按逐文件 SHA 锁定，不豁免目录。
- `git diff --check`、`compileall`、配置/registry JSON 校验通过；论文目录 clean。
- CUDA 训练 smoke 没有运行，因为 4090 正在运行 ShanShui P1/P2 且显存约 18.8 GiB 被占用；E/P CPU smoke 是规格明确允许的空闲 GPU 不可用分支。全量 V18 CUDA cache rebuild、Full Test750/All750 质量验收均未运行。
- 4090 每批文件清单与逐文件删除回执在被忽略的 `.work/weave_consolidation_20261213/`；3060 逐路径回执在各自 `I:\Latent_Style\WEAVE\cleanup_receipts\` 与 F 盘 cleanup receipts。所有只读备份仍在其原 E/Z 私有根；没有复制整仓或把退役模型搬到冷档。
- 截止当前已归因退役的资产规模：4090 archives 412.98 GB logical + runs 208.49 GB logical，3060 I/F 合计 40.78 GB logical，合计约 662.25 GB logical。该数按批次 receipts 汇总，另有上述 379.25 MB 未归因 TRT 删除不计。不能基于已登记候选计算“≥90% 数量/≥80% 大二进制”门槛，因为启动时未形成跨两机统一候选分母；在可达且获得确切终态证据的退役组上已实际删除数千模型和张量文件。4090 剩余最大保护/待核大项包括 ShanShui 用户项目、WEAVE 24H 已完成但含 P11 来源的 423.42 GB 执行目录、被冻结的新域 ADAPT_R5 41.71 GB / ADAPT_P2A 14.89 GB 子树，以及 V18/V32 训练 cache 和 V22 E teacher pool；未把它们算入已删除退役候选。
- 变更按主题作本地 git commit；不 push、不改公开仓库权限、不改写 Git 历史。未跟踪用户文件 `WEAVE_FINAL_CONSOLIDATION_SPEC.md` 和 Shan-shui 配置不纳入提交。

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
