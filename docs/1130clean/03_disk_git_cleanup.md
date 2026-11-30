# 4090 磁盘与 Git 占用

> 实时只读快照：2026-11-30T10:16+08:00。R4 续跑 PID 1962659 仍在运行。没有删除文件、计算内容 hash、执行 Git GC 或历史改写。

## 实时容量

| 文件系统 | 总容量 | 已用 | 可用 | 使用率 |
|---|---:|---:|---:|---:|
| `/root/Workspace` (`/dev/nvme1n1p1`) | 3.44 TiB | 2.97 TiB | 304.83 GiB | 91% |
| `/` overlay | 1.72 TiB | 1.61 TiB | 19.01 GiB | 99% |

Workspace 尚有容量；根 overlay 接近满。后续作业输出留在 `/root/Workspace`，别把新增缓存写入 overlay。

## Workspace 大目录

这是 2026-11-30 04:08 的分配块扫描快照：

| 路径 | GiB | 内容 | 当前判断 |
|---|---:|---|---|
| `/root/Workspace/WEAVE/runs` | 699.58 | WEAVE 模型、训练输出、评分、缓存和数据 | 逐实验台账见 [cache_disposition.csv](data/cache_disposition.csv) |
| `/root/Workspace/xy/DiT/assets` | 446.63 | DiT 数据资产 | 独立项目，保留 |
| `/root/Workspace/xy/DiT/archive_experiments` | 91.44 | DiT 历史实验数据 | 独立项目，保留 |
| `/root/Workspace/data/wikiart_512_raw` | 74.92 | WikiArt 原图 | 共享数据源，保留 |
| `/root/Workspace/data/wikiart` | 47.85 | WikiArt 处理数据 | 共享数据源，保留 |
| `/root/Workspace/xy/DiT/.git` | 49.17 | DiT Git history/object store | 独立仓库，保留 |
| `/root/Workspace/WEAVE_VAE` | 47.67 | WEAVE VAE 实验与模型 | V2 失败序列已清 9.98 GiB；其余应单独审计 |
| `/root/Workspace/models` | 45.74 | 预训练模型/backbone | 依赖项；需先备份可加载再评估 |
| `/root/Workspace/xy/moss-calli-20261104` | 42.15 | MOSS 实验资产 | 独立项目 |
| `/root/Workspace/BACKUP_v68_base` | 38.58 | 备份目录 | 先核实来源/可恢复性 |

## 4090 缓存和结果空间

从 WEAVE runs 下 1,065 个目录合计派生数据约 **559.27 GiB**。缓存已按逐文件内容、生成入口、R4 主线引用、评分和清理建议录入 [cache_disposition.csv](data/cache_disposition.csv)。

| 大类 | GiB | 已确认的处理方向 |
|---|---:|---|
| 所有 raw 输出 | 514.41 | 1,030 个目录有对应评分 JSON；保正式点、因果对照、论文图，普通扫参 RGB/latent 可在保分数后清理 |
| cache | 15.95 | V18/V19/V21/V28/V32/V34 有正在使用的训练输入；其余可重建项逐个判断 |
| calibration | 9.16 | train-calib 300 task 用于参数选择，保留 |
| 生成 latents | 8.24 | Sparse16 166 臂的正式 latent；保留，以便从 latent/measured 重建样图 |
| holdout | 5.72 | 独立数据划分和模型泛化证据，保留 |
| pools | 5.02 | Pool C/V22_clean 是 R4 活动训练输入；Pool A/B 旧教师池留复现；聚合后 shard 可删 |

最大 raw 分组历史快照：V35 `146.07 GiB`、Sparse16 `103.07 GiB`、V27 Mainline `46.60 GiB`、V34 `38.93 GiB`、V33 `32.63 GiB`、V31 `22.90 GiB`、V32/V26 各约 `22.32 GiB`。Sparse16 raw 已删除，其余仍逐臂判断，见缓存台账。

## `/root/.cache` 与 `/tmp`

`/root/.cache` 实测约 24.42 GiB：pip `16.85 GiB`（wheel/HTTP/build 缓存），Hugging Face `3.07 GiB`（模型仓库），Torch `4.37 GiB`（Hub/Inductor），ModelScope `0.14 GiB`，其余 conda/matplotlib/thumbnail 很小。来源是 pip/Hub/框架按需下载或编译；先核对预训练依赖和在途进程使用，再按子目录决定可重建删除。

`/tmp` 最大项：torchinductor `4.04 GiB`（编译缓存）、`_diag12ch` `2.75 GiB`、`smoke_unfreeze` `2.44 GiB`、`_smoke_base` `2.21 GiB`、`_smoke_12ch` `1.10 GiB`、`audit_ck` `0.89 GiB`、`_smoke_v48c` `0.79 GiB`。目前不属于 WEAVE cache plan；需根据目录内 manifest、日志、checkpoint 和是否有活跃进程单独归属。

## Git 状态

- 本地 WEAVE 约 1,092 个可达提交；有 `main`、一个 `backup/pre-refactor-20261130_022405` 和多个远端分支，无 tag。
- `git count-objects -vH`：loose `106.08 MiB`、4 个 pack `102.46 MiB`，prune-packable 和 garbage object 为 0。
- 只读 `git fsck` 显示 unreachable commit/tree/blob 和 stale temp pack。工作树含未提交 R4 改动，本轮不跑 GC/prune/reset，不删 stale pack。
- 4090 的 WEAVE 工作树没有 `.git`；其目录空间不能通过本地 Git GC 释放。DiT `.git` 49.17 GiB 属独立项目，本轮保留。

## 当前清理量

| 项目 | 可释放潜力 | 当前状态 |
|---|---:|---|
| 同一训练轨迹中间 checkpoint | 3.595 GiB / 92 files | 已精确列提案，尚未删除 |
| Sparse16 raw | **已释放 103.04 GiB / 180 arms** | 删除 17,100 个 batch/meta 文件；180/180 measured 保留，latent/trace/state/report 保留 |
| 已评分历史普通 raw | 粗略候选约 382.94 GiB | 尚未删除；先逐臂排除 selected、wrong-target、paired control、论文引用/代表图，再做 exact 清单 |
| 可重建 cache 与聚合池 shards | 初步约 5–8 GiB | 多数非活动依赖；每个目录已有具体建议，执行前重查引用、完整性和 stat |
| `/root/.cache` 与 `/tmp` | 约 30 GiB 以上 | 当前未纳入执行清单；按 pretrained dependency、活跃进程和再下载成本逐项处理 |

前次 VAE V2 清理已删除 8 个失败序列中间点，释放 `10,711,069,360` bytes（约 9.98 GiB），保留 step1800。本次删除 Sparse16 180 臂的 17,100 个 raw 文件；4090 Workspace 可用空间从 320,100,847,616 增至 430,776,160,256 bytes，净增 `110,675,312,640` bytes（103.04 GiB）。逐文件 inode/mtime/bytes 与删除记录见 [sparse16_raw_deletion.json](data/sparse16_raw_deletion.json)。

checkpoint 计划仍为 `PROPOSED_ONLY_NOT_EXECUTED`，缓存计划也没有删除路径。全部删除需等用户统一操作要求，再执行最新 stat 复核并记录真实 `df` 变化。
