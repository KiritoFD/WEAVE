# 4090 磁盘与 Git 占用

> 容量快照：清理前2026-11-30 17:57 CST、清理后19:02 CST。4090在该时点空闲；按范围移除了根盘安装缓存和V22/V23/V25 PNG副本，Z盘PNG冷备保留。此后独立暴露出已评分raw批次误删事故，见[完整清理记录](README.md)，故本表不是单一“无数据删除”的汇总。

## 2026-11-30 盘前/盘后容量快照

| 文件系统 | 总容量 | 盘前已用 | 盘前可用 | 盘前使用率 |
|---|---:|---:|---:|---:|
| `/root/Workspace` (`/dev/nvme1n1p1`，容器 bind 子目录) | 3.44 TiB | 2.82 TiB | 453.21 GiB | 87% |
| `/` overlay | 1.72 TiB | 1.61 TiB | 18.63 GiB | 99% |

这是盘前快照。清理下载缓存和图库后，19:02 CST 实测 `/` 可用 **40.64 GiB**，`/root/Workspace` 可用 **512.90 GiB**。Workspace 可用空间增加 **60.07 GiB**；根 overlay 增加 **22.00 GiB**，两者分别记录。容器内可见 Workspace 文件约 **1.57 TiB**，设备 `df` 用量约 **2.82 TiB**，差约 **1.25 TiB** 无法在容器挂载中归账。详细前后值见 [执行台账](data/cleanup_execution_20261130.json)。

## Workspace 大目录（2026-11-30快照）

目录基于 16:08 复扫；WEAVE 和 DiT 总量用 17:57 补测值：

| 路径 | GiB | 内容 | 当前判断 |
|---|---:|---|---|
| `/root/Workspace/WEAVE` | 盘前 550.91 | 活跃 CLEAVE 主树；其中 runs 盘前 540.99 | raw/measured/cache 有交叉依赖，逐臂表见 [cache_disposition.csv.gz](data/cache_disposition.csv.gz)。PNG 移除后主树减少约 60.04 GiB 分配块。 |
| `/root/Workspace/xy/DiT` | 475.44 | DiT 独立仓库；assets 216.12、archive_experiments 91.44、.git 49.17 | 本轮只记录，占用最大 asset 子项见下文 |
| `/root/Workspace/xy/DiT/assets/eval1123_vision_judge` | 92.24 | DiT 视觉评测输入/结果 | 独立项目，待 DiT 文档映射后再决定 |
| `/root/Workspace/data/wikiart_raw_512` | 74.92 | WikiArt 原图 | 共享数据源，保留 |
| `/root/Workspace/data/wikiart` | 47.85 | WikiArt 处理数据 | 共享数据源，保留 |
| `/root/Workspace/xy/DiT/.git` | 49.17 | DiT Git history/object store | 独立仓库，保留 |
| `/root/Workspace/WEAVE_VAE` | 47.67 | WEAVE VAE 实验与模型 | V2 失败序列已清 9.98 GiB；其余应单独审计 |
| `/root/Workspace/models` | 45.74 | 预训练模型/backbone | 依赖项；需先备份可加载再评估 |
| `/root/Workspace/xy/moss-calli-20261104` | 42.15 | MOSS 实验资产 | 独立项目 |
| `/root/Workspace/BACKUP_v68_base` | 38.58 | 备份目录 | 先核实来源/可恢复性 |

## 4090 缓存和结果空间（清理前盘点）

2026-11-30 16:08复扫得到清理前`runs/` **540.99GiB**；盘后逐原始目录又复核raw为**370.696GiB / 14,847 files**。稍后另一项删除操作造成3,322个已评分旧raw batch意外丢失，约55.42GiB；损失记录见[事故执行文件清单](data/old_raw_cleanup_execution_20261130.json)，不能从Scores/meta存在推断原始RGB/latent仍完整。其余空间组表来自不同盘前时间点，是事故前量级，不代表事故后的当前占用。measured、cache/pool、calibration、holdout、latents用途见[逐文件台账](data/cache_disposition.csv.gz)。旧inventory的514.41GiB是更早快照。

| 大类 | GiB | 已确认的处理方向 |
|---|---:|---|
| 所有 raw 输出（盘后实测） | **370.696** | 包含关键模型输出、校准、holdout、历史 sweep，本次未触碰 |
| cache | 16.486 | 当前 R4 输入保留；非活动 cache 候选为 4.14 GiB，另有 2.02 GiB 在下方 pools 中 |
| calibration | 9.16 | train-calib 300 task 用于参数选择，保留 |
| 生成 latents | 8.24 | Sparse16 已保留臂的正式 latent；保留，以便从 latent/measured 重建样图 |
| holdout | 5.72 | 独立数据划分和模型泛化证据，保留 |
| pools | 5.02 | Pool C/V22_clean 是 R4 活动输入；Pool A/B 是历史 teacher。2.02 GiB A/B/V22_clean shards 经 tensor 等值验证但保留 build-resume 能力；Pool C shards 保留落选的 560 个候选 |

PNG gallery 与 raw/measured 不等同：`png_750` 是 512 RGB 展示图，raw 是 RGB/latent batch，measured 是裁判 features 与数字。V22/V23/V25 的 154,500 张 PNG 已移除 4090 副本，原件保留在 Z 盘；路径与大小全匹配，所有 PNG 解码及尺寸检查通过。

盘后初始复扫raw为 **370.696 GiB / 39 个raw目录 / 14,847个文件**。随后发生3,322个已评分旧raw batch意外删除，约55.42GiB；因此370.696GiB是事故前体量，不可作为事故后raw总量。归档清单支持逐臂检查缺失，Scores/meta仍在不能恢复已删RGB/latent。run汇总最大项为V35 146.80GiB、V27 Mainline 39.28GiB、V34 34.25GiB、V33 25.42GiB；含calib/holdout子目录，不可重复相加。详见[容量复核](data/live_disk_20261130.json)、[作用域清理记录](data/cleanup_execution_20261130.json)与[事故记录](data/old_raw_cleanup_execution_20261130.json)。

## `/root/.cache` 与 `/tmp`

清理前 `/root/.cache` 约 **24.42 GiB**：pip download 为 16.83 GiB；Torch 为 4.36 GiB（含 model checkpoints 与 compile cache）；HuggingFace 为 3.07 GiB；ModelScope 为 0.14 GiB。pip 下载缓存已清，模型权重与其他缓存仍保留，不能整目录清。

`/tmp` 共 **48.59 GiB**，包括旧归档、包安装暂存、编译缓存和独立训练目录。可以回收的项与仍含独立 checkpoint 的目录见下文。

## Git 状态

- 4090 的 WEAVE 工作树没有 `.git`，没有可通过 Git GC 回收的 WEAVE 远端空间。DiT `.git` 49.17 GiB 属独立项目，保留。
- 本地 WEAVE 仅记录已有只读核对：`main` 可达 838 个提交，全部 refs 可达 1,122 个；4 个 pack 合计 208.65 MiB，loose 对象 4.76 MiB。有未提交改动和备份分支，未改写历史。这些对象不占 4090 容量。

## 当前清理量

| 项目 | 可释放潜力 | 当前状态 |
|---|---:|---|
| 同一训练轨迹中间 checkpoint | 3.595 GiB / 92 files | 旧提案，尚未执行；需要重核文件及保留点 |
| Sparse16 raw | **已释放 103.07 GiB / 180 arms** | 删除 17,100 个 batch/meta 文件；180/180 measured 保留，latent/trace/state/report 保留 |
| 已评分旧 raw 批次损失 | **意外实际释放 55.42 GiB / 3,322 文件 / 132 臂** | 脚本 preview 分支误入 unlink。之后逐臂确认完整 task750 score/measured 和五个 source-style 代表 batch 仍在；被删原始 batch 未找到备份。详见执行事故记录。 |
| V25 reference features | 2.79 GiB / 1,778 文件 | R4 不读，但 V25 inference 会用；可重建。待关闭 V25 路线并记录 encoder 后再考虑。 |
| V28 池 build shards | **2.02 GiB / 72 文件** | A/B/V22_clean shards 与 aggregate 逐行等值，可直接重建分片不需重跑 teacher；会失去断点续跑。Pool C 还含 560 个落选候选，保留。 |
| V33 消融 features | **1.35 GiB / 3 文件** | 默认 R4 路径不读，固定输入可重建；消融路线关闭后可列为候选。 |
| pip 下载 cache + pip unpack | **18.85 GiB / 3,009 文件** | 已删除；pip 仍可正常调用。 |
| conda archives | **3.14 GiB / 234 文件** | 已移除 dry-run 列出的 234 个 tarball；环境与展开包保留，conda CLI 验证通过。 |
| V22/V23/V25 PNG 备份 | **60.04 GiB allocated / 154,500 文件** | 已完整验证 Z 盘冷备并删除 4090 副本；其他 run 资产保留。 |
| `/tmp` 旧实验、归档和模型 | 数十 GiB | 按项目找配置、指标、最终权重和归档副本；候选不等于可删除。所有预训练权重继续保留。 |

## 文件系统与挂载边界

| 挂载点 | 总量 | 已用 | 可用 | 判断 |
|---|---:|---:|---:|---|
| `/root/Workspace` nvme | 3.44 TiB | 2.76 TiB | **512.90 GiB** | 清理后空间；大项目、模型和共享数据所在盘 |
| `/` overlay | 1.72 TiB | 1.58 TiB | **40.64 GiB** | 清理后空间；剩余 Inductor cache 和模型权重仍保留 |

4090 全程盘点以 mount 为边界：`/root/Workspace` 与根 overlay 是两个文件系统；`/workspace/xy/DiT` 位于根 overlay，`/root/Workspace/xy/DiT` 位于 NVMe Workspace，device/inode 不同，**不是同一目录别名**。禁止把两个目录的容量相加为同一份，也不要将 overlay 的空间释放量报告成 Workspace 空间。

### 根 overlay 上的大户

| 路径 | 占用 | 内容与处置 |
|---|---:|---|
| `/opt/conda` | 盘前 84.33 GiB | envs 55.7 GiB，pkgs 13.4 GiB，base lib 13.2 GiB。`cu121` 是 R4 依赖；234 个下载 archives 已清，环境和已展开包保留。 |
| `/root/.cache/pip` | 盘前 **16.83 GiB / 2,735 files** | 已执行 `pip cache purge`；盘后 pip 可用，剩余 14 个小文件合计约 0.05 MiB。 |
| `/tmp/pip-unpack-*` | 盘前 **2.02 GiB / 238 个目录 / 274 个文件** | 逐项确认早于 7 天且无安装进程、打开文件后删除；盘后目录数 0。 |
| `/tmp/torchinductor_root` | 4.04 GiB 文件分配量 | 编译器 kernel cache，可重建；本轮保留。 |
| `/root/.cache/torch/inductor` | 1.70 GiB | 编译 kernel/Fx cache；本轮保留。 |
| `/root/.triton/cache` | 0.13 GiB | Triton 编译 cache，可重建，节省量小，保留。 |
| `/root/.cache/torch/hub/checkpoints` | 2.23 GiB | DINOv2、VGG16、PyIQA、ResNet 预训练文件；包括 707 MB 的未完成 `.part`。所有真权重保留；仅确认 `.part` 无下载进程且有完整副本后再单独处置。 |
| `/root/.cache/huggingface/hub` | 3.06 GiB | CLIP、DINOv2、HCSU 模型快照。属于推理依赖，核验可加载备份之前保留。 |
| `/root/.cache/modelscope` | 0.14 GiB | 手写 OCR ConvNeXt 权重，保留。 |
| `/tmp/_diag12ch`, `/tmp/smoke_unfreeze`, `/tmp/_smoke_base`, `/tmp/_smoke_12ch`, `/tmp/_smoke_v48c` | 合计约 9.29 GiB | 9 月训练快照、poster 和 `_active_ckpt_dir.txt`。需按配置/结果与正式 checkpoint 对照后裁剪中间点，不按 `smoke` 名字整目录删除。 |
| `/tmp/audit_ck`、`/tmp/s32c_best_80000.pt` | 0.89 GiB、1.12 GiB | 模型 checkpoint；出处、指标和用户目录副本尚未核实，保留待追溯。 |
| `/tmp` 临时归档 | 见下表 | 逐包区分：两份有正式展开目录匹配，一份含缺失的独立权重，其余暂留。 |
| `/tmp` 已关闭实验目录 | 数十 GiB | 另有 9 月中间输出、特征 NPZ、论文图、备份包；逐项目核对权重/指标/报告后列出，不作整体清理。 |

盘前 18.85 GiB pip 下载/解包与 3.14 GiB Conda 下载归档已处理。操作前确认没有安装、下载进程或目标文件 open FD；238 个过期解包目录逐项复核后移除，Conda dry-run 列出的 234 个归档逐个检查后删除。overlay 可用空间从 `20,007,161,856` 增至 `43,633,971,200` bytes，19:02 再复核为 `43,633,758,208` bytes。Conda 环境与已展开包未清除，pip/conda CLI 验证通过。详见 [清理执行台账](data/cleanup_execution_20261130.json)。

### `/tmp` 归档的去留

| 文件 | 分配量 | 结论 |
|---|---:|---|
| `train256_full.tar` | 5.89 GiB | 124,486 个文件与 DiT_clean 的 `output/train256` 路径、长度全匹配；正式源保留，临时包列回收候选。 |
| `font_slots.tgz` | 0.51 GiB | 72,790 个文件与 DiT 的 `data/font_slots` 路径、长度全匹配；临时包列回收候选。 |
| `style_matrix_inputs_20261026.tar` | 5.66 GiB | 53,620 个文件中 53,619 个在正式 DiT 树路径、长度匹配，剩下一个约 1.70 GiB 的 P1 `0010000.pt` 未匹配；整包保留。 |
| `src_payload.tar.gz`、`code_sync.tar.gz`、`sync_src.tgz` | 3.07 GiB | 三包清单不同，含 `src`、`tools` 或 `tests`；已识别用途，未证实可由正式仓库完整恢复，暂留。 |
| `eval10000.tar.gz`、`s32c_best_80000.pt` | 0.79 / 1.12 GiB | 分别是十个训练时点的渲染和单独模型权重；未核实等价副本，保留。 |
| `_diag12ch`、`smoke_unfreeze`、`_smoke_base`、`_smoke_12ch`、`_smoke_v48c` | 9.29 GiB | 含多个独立 smoke/diagnostic 的权重；不能以目录名整删。只凭文件名确定有同轨迹的早期点约 2.86 GiB，另列待复核、未计入回收容量。 |

上述归档、旧训练和评测目录检查时没有打开的文件句柄。详见[归档与目录证据](data/tmp_asset_archive_audit_20261130.json)。

### 旧 raw 误删除事件（11 月 30 日约 13:41 CST）

本轮用户要求检查和规划其余 WEAVE 清理，尚未指示执行这 132 个旧 raw 臂。执行清理脚本的 preview 路径误把 3,322 个 batch 文件送入 `unlink()`。文件范围完全等于计划中逐文件列出的 V24、V26、V27 Mainline、V30、V31、V32、V33、V34、V35 普通扫参输出，未触及其他 run、模型 checkpoint、cache、measured、meta 或项目目录；但这仍是未获本轮授权的删除。

- 4090 Workspace 可用空间从 `422,761,926,656` 增至 `482,273,361,920` bytes；净增 `59,511,435,264` bytes（55.42 GiB）。
- 事后读取每个剩余 `meta.json` 和 measured `eval.json`：132/132 臂仍各有完整 750 task score rows（600 cross、150 same）和每臂 5–10 个剩余 batch。
- 被删的是精确计划中各评测臂数量不等，共 3,322 个文件；全量 raw RGB/latent 已不能由远端恢复。报告指标仍完整；保留 batch 可让每类/画派图片例可查看，但覆盖并不等于全量复现。
- 根因是执行脚本的 preview 分支在完成完整预检后没有早返回，却继续 unlink。旧脚本入口已禁止执行或重建清单；计划、事后日志和修正脚本保留供审查。
- 事故外没有清理 cache、checkpoint、包、目录或 Git 历史。本地 PNG 备份和 UTF-8 文件名归一化不触及源端；之后只读 raw 复核使用独立 `--verify-after` 分支。

### Workspace 与其它仓库

| 路径 | 占用 | 决定 |
|---|---:|---|
| `/root/Workspace/xy/DiT` | **475.44 GiB** | `.git` 49.17 GiB；assets 216.12 GiB，其中 `eval1123_vision_judge` 92.24 GiB；archive_experiments 91.44 GiB；data 40.84 GiB；exp-std 24.63 GiB。独立项目，本轮只记账。 |
| `/workspace/xy/DiT` 与 `/workspace/xy/data` | 约 0.004 GiB 仓库骨架；数据 **149.64 GiB** | 都是 overlay 路径，与 NVMe 上的 `/root/Workspace/xy/DiT` 分开统计。`data` 主要是 processed 和 abo_raw。 |
| `/root/Workspace/WEAVE_r4_day_20261130_0210` | 51.21 GiB | 独立 R4.1 当天工作副本；最新历史报告为 `COMPLETE_WITH_GAPS`（9 reused、62 done、4 optional 未实现、3 failed）。4090 GPU 空闲，进程表无 runner。保留报告、训练权重与状态。 |
| `/root/Workspace/WEAVE_r4_cont_20261129_2243` | 10.62 GiB | 旧 continuation 副本。含 4.58 GiB raw 与 5.98 GiB 训练权重/资产，不因日期旧而视为副本；对照当天快照恢复来源后再处理。 |
| `/root/Workspace/data` | 122.7 GiB | WikiArt raw 74.9 GiB + processed 47.9 GiB，是多项目共享源数据，保留。 |
| `/root/Workspace/models` | 45.8 GiB | Qwen Image 2.1 30.9 GiB + FLUX.2 Klein 14.9 GiB，均为预训练权重，保留。 |
| `/root/Workspace/DiT_clean_v5_20261128` | 33.53 GiB | 独立 DiT 结果副本；与 K/S4/S5 配方、指标、checkpoint 对照完再做去重。 |
| `/root/Workspace/WEAVE/backups/r4_assets_20261129_2303` | 9.55 GiB | R4 training-assets tar 与 manifests，属于续跑恢复备份，保留。 |
| `/root/WEAVE_v36` | 26.8 GiB | 单独 V36/V37 研究项目，含 V36 foundation、paper audit、V37 editing；保留结论/最终权重后才可裁剪已关闭阶段。 |
| `/root/Workspace/WEAVE_VAE` | 47.7 GiB | 独立 VAE 工作区；V2 失败序列已清，剩余模型逐 run 核验前保留。 |

其余 Workspace 大项：3DTex 33.30 GiB、Qwen calli 30.22 GiB、HCSU 18.27 GiB、hf_cache 15.17 GiB。`BACKUP_v68_base` 有两次 V68 运行及 active pointer，须与主树和最终报告核对才能判断是否为副本。共享源数据、模型、独立项目和备份均继续保留。

前次 VAE V2 清理释放约 9.98 GiB；Sparse16 删除 17,100 个 raw 文件、释放 110,675,312,640 bytes（103.07 GiB）。另一次误删 3,322 个 raw batch，Workspace 增量为 59,511,435,264 bytes（55.42 GiB）。记录见 [Sparse16 日志](data/sparse16_raw_deletion.json) 与 [事故执行记录](data/old_raw_cleanup_execution_20261130.json)。

旧 checkpoint 计划为 `PROPOSED_ONLY_NOT_EXECUTED`，92 个同轨迹权重合计 3.59 GiB 未删。WEAVE cache 和预训练权重未删。1,853 个 Workspace cache 候选全部核对 stat，0 个 open FD；全程无 hash。PNG 备份路径、大小与图片解码均通过，Z 盘归档保留。详见 [cache candidate audit](data/live_cache_candidate_audit_20261130.json)、[V28 tensor audit](data/v28_pool_shard_audit_20261130.json)、[PNG backup audit](data/png_z_recheck_20261130.json) 与 [清理执行记录](data/cleanup_execution_20261130.json)。132 臂 raw 清单仅作事故记录，禁止重放。
