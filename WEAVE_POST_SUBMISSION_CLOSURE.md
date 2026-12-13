# WEAVE / HELIOS 投稿后全仓收束与双机资产治理

**执行模型：Codex 6 Astra（使用用户已选择的模型，预算不限）**  
**任务性质：实际执行的工程维护任务，不是只写审计报告**  
**基准日期：2026-12-13（北京时间）**  
**仓库：`KiritoFD/WEAVE`；ICME 2027 Regular Track，Paper #591 已提交**  
**并行：最多 20 个同时存在的 subagent；主 agent 统一决策、调度、验收和提交。**

> 先冻结论文及其完整证据链，再整理文档、资产、运行记录与磁盘。把 WEAVE 从持续迭代的研究工作区收束成一个长期可维护、可复现、可恢复的研究仓库。预算不限意味着可以充分审计、逐文件验证、复核历史和恢复演练，不意味着可以无限占用 GPU、无限复制大文件、放松删除门槛或公开未发表论文资产。

## 0. 当前仓库事实与执行范围

以下为本任务书编写时通过 GitHub 仓库读取的基线，**不是两台机器的实时盘点**。执行时先重新解析本地/远端 HEAD、未提交修改、活动队列、文件路径和存储状态。若与下述事实不同，保留基线并记录变化；实际提交包与现场可验证证据优先。

- `main` 读取时 HEAD：`731b61f0e9da27f3173399d6d76d2a7e27bd884d`。递归 Git tree 有 4,287 个条目（含目录），未被截断；GitHub 仓库元数据显示约 511,222 KB 仓库体积，且仓库为 public。此数字不是本地磁盘实占，也不是可回收空间。
- 当前根目录存在 `AGENTS.md`、`.agent_goal.md`、`README.md`、`REPRODUCE.md`、`cleanup.md`、`CLEAVE_R5.1_SCRATCH_4090_16H.md`、`icme2027/`、`aaai2027_v4/`、`AuthorKit27/`、`Shanshui/`、`src/`、`exp/`、`tools/`、`runs/`、`deliver/`、`docs/`、`deploy/`、`backups/`、`tmp/`、多份 `.chart-data-*` 及临时文件。历史目录和运行目录中已有大量可追溯材料，不能一律归为垃圾。
- `AGENTS.md`、README、旧 `.agent_goal.md` 仍有 CLEAVE/V35/PRISM 阶段的当前状态或过期排队指令。**文档当前状态落后于 HELIOS 投稿事实**；优先纠正入口和指向，不机械重命名历史代码或篡改历史记录。
- 已存在较好的维护基础：`scripts/maintenance/inventory.py`、`src/infra/cleanup/clean_3060.ps1`、`src/infra/cleanup/clean_3060_small_transfers.ps1`、`src/infra/experiments/storage.py`，以及此前清理的 plan、receipt、inventory、manifest。不要再平行发明一整套相互冲突的台账。
- `ssh 4090` 历史项目根 `/root/Workspace/WEAVE`，Linux；`ssh 3060` 历史为 Windows Server，可能有 WSL、junction、独立 E:/F:/I: 数据盘和本地转发。路径、主机及 GPU UUID 必须现场复核，不能按旧 SSH alias 配置盲目执行。工作站历史根 `G:\WEAVE`，也需现场确认。
- 本轮包括：仓库文档与导航整理、Git 工作树与历史资产盘点、论文/部署/训练/评测资产备份、4090/3060 日志及实验索引收束、两机 WEAVE 范围内的安全磁盘清理、恢复演练及可审阅交付。
- 本轮不包括：重新训练、增加实验、修改已投稿论文及结果、扩大到其他项目的机器清理、发布新论文版本、公开资产、重写 Git 历史或自动合并主分支。

### 0.1 必读入口（先读再做）

从现有结构进入；不存在的路径标 `MISSING`，不要造文件填补历史证据。

| 类别 | 仓库相对路径 |
|---|---|
| 执行规则 | `AGENTS.md`、`.agent_goal.md`、`.gitignore`、`.gitattributes`、`paths.py` |
| 导航与复现 | `README.md`、`INSTALL.md`、`REPRODUCE.md`、`docs/README.md`、`docs/reproduction/README.md`、`docs/reproduction/ASSET_MANIFEST.md`、`docs/reproduction/EVALUATION.md` |
| 投稿权威 | `icme2027/README.md`、`paper.tex`、`paper.pdf`、`supplementary.tex`、`supplementary.pdf`、`supplementary.zip`、`ADOPTED_CKPT_AND_RECIPE.md`、`FIGURE_PROVENANCE.md`（后七项均在 `icme2027/`） |
| 最新实测 | `docs/performance/data/paper_frontier_final.json`、`paper_frontier_raw_4090.json`、`holdout_new_20261212.json`（后两项在同目录），`docs/performance/P3_10H_FINAL_REPORT_20261212.md`、`P4_8H_FINAL_REPORT_20261212.md`、`P4_P11_INFER_SEARCH_20261212.md`、`VLM_PERCEPTUAL_EVAL_20261213.md`（同性能目录） |
| 历史研究 | `docs/performance/MASTER_LEDGER.md`、`docs/exp/EXPERIMENT_LEDGER.md`、`docs/exp/EXPERIMENT_OVERVIEW.md`、`docs/exp/BEST_RECIPES.md`、`docs/exp/negative-results/NEGATIVE_RESULTS.md`、`docs/ablation/`、`docs/archive/README.md` |
| 早停与 2B 研究 | `docs/performance/EARLY_STOP_INTERNAL_SIGNALS_20261212.md`、`docs/performance/INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md`、`docs/performance/all_ckpts_metrics_20261211.csv`、`docs/performance/curve_sweep_all750_20261212.csv`、`docs/experiments/p_2b_aligned_10h_20261212/` |
| 既有维护 | `cleanup.md`、`docs/engineering/PROJECT_CLOSURE.md`、`docs/training/BACKUP_PLAN_20261209.md`、`docs/training/CLEANUP_AND_RETENTION_20261209.md`、`docs/training/ASSETS_AND_REBUILD.md`、`docs/exp/WEAVE_CLEANUP_PROGRESS_20261210.md`、`docs/exp/WEAVE_4090_STORAGE_DECISION_20261211.md` |
| 交付/部署 | `deliver/README.md`、`deliver/checkpoints/INDEX.md`、`deliver/checkpoints/MANIFEST.json`、`deploy/README.md`、`deploy/training/README.md`、`docs/system/final/` |
| 既有清理历史 | `docs/archive/historical/operations/1130clean/`、`docs/engineering/data/`、`docs/exp/WEAVE_CHECKPOINT_CLEANUP_*`、`docs/exp/WEAVE_RUNS_FILES_*` |

## 1. 不可违背的约束与执行授权

### 1.1 投稿冻结与双盲隔离

1. **ICME #591 真实上传的 `paper.pdf` 和 `supplementary.zip` 是最终不可变资产。** 用用户本地提交副本、下载后的 CMT 副本或现有明确标记的提交快照确认实际字节。不能用 GitHub 最新 PDF 的文件名、大小、mtime 或最新报告推断二者相同。对照提交时间和本地候选 SHA256；若无法获得上传原件，记录 `SUBMITTED_BYTES_UNVERIFIED`，保护全部合理候选，不要生成“疑似最终版”覆盖原文件。CMT 登录/邮件/账号仅由用户已有授权决定，不读取密码或会话令牌。
2. `icme2027/` 的已投稿正文、补充材料、图表原始输入及编译环境只做只读核对和复制归档。禁止改 `paper.tex`/PDF、重画最终图替换、重包装提交 ZIP、改指标或“顺手修错字”。允许另建只读差异报告；复编译在独立目录，输出标 `REBUILT_NOT_SUBMITTED`。
3. 当前 GitHub 仓库为 public。为避免在审期间扩大身份和投稿内容的关联，完整维护成果、提交编号、CMT 回执、精确投稿资产、机器真实路径、内部日志、未公开 ckpt/数据只写在本地私有目录或已确认私有的备份目标。**不 push 到 public、不开 public PR、不创建公开 release/tag、不上传对外制品、不修改仓库可见性**，不在公共 README 追加稿件身份关联。审计现有公开内容及 Git 历史中的匿名风险，单独私下报告；可见性调整由用户决定。本地工作分支可提交以便审阅，公开同步等待明确授权。
4. `aaai2027_v4/`、早期论文源、中文讲稿、展示 PPT、审稿记录及其他版本是不同谱系，保留并标记边界；不根据目录名称推断是否已提交、发表或撤稿。

### 1.2 机器与科学资产保护

- CPU 优先。不得启动训练、全量 GPU 评测、自动性能优化、杀进程、重启服务/容器/宿主机或改 SSH、驱动、系统配置。`nvidia-smi` 等轻量巡检允许；必要的复现默认 CPU 小样本和静态校验，GPU 复现可给出命令和未执行说明。
- 4090 上现有 Shan-shui、DiT 或其他用户任务，以及 3060 上可能存在的服务/训练全部保护；即使进程空闲也不能断定服务废弃。不得触碰非 WEAVE 数据、用户 home 全局缓存、系统盘、其他项目 venv/conda/HF/Torch 缓存、SSH credentials。共享缓存按真实依赖及所有消费者判断。
- 活动、待运行、失败后可能恢复的任务及 release 全部锁定。任何文件仍被读取、写入、mmap、打开、被脚本/服务/任务调度引用，或存在无法解释的锁，均标 `ACTIVE_OR_UNKNOWN` 不删除；不删除 live log，也不旋转其日志以“节省空间”。
- `src/` 活跃实现；`paths.py` 保持根位置；`exp/`、`tools/` 的研究原件及 `tools` 中被活跃代码依赖的钉住包不机械迁移。遵守 AGENTS 现有规则：活跃 Python 每文件 ≤1500 行，每目录直接 `.py` ≤10；历史例外保持，不因本次整理引入大规模重构。
- 不改训练/推理语义、权重、数据内容、评测合同和论文数字。未验收/缺失/失败必须如实保留，禁止把计划写成结果、把旧实验包装为新实验、或以文件名推断 checkpoint 身份。
- 不使用 `git reset --hard`、`git clean -fdx`、强推、历史重写、无界 `rm -rf`、`Remove-Item -Recurse -Force`、`docker system prune`、全局 `conda clean`、`find ... -delete` 之类全量清除。不得借助其他 shell、SSH、agent 或权限通道绕过工具的删除保护和审批。

### 1.3 本轮的删除权限（实际执行，不止 dry-run）

用户已要求同时整理 4090 和 3060 并清理磁盘，故对**明确无损、在 WEAVE 范围内的可再生临时物及已验证冗余物**，完成后述审计、备份和独立复核后，可以实际删除，无需逐个向用户确认。历史记录中“4090 不清理”属于当时范围，本轮仅在此新授权范围内开展；既有科学资产保护仍有效。

但遇到唯一科学原件、不可证明恢复的产物、有损裁剪、旧训练轨迹删减、需要改 Git 历史、公共发布、跨项目数据或机器状态不明，必须停止该项并列明原因；等待用户明确选择，而不是用预算替代授权。既有维护规则若要求人工审阅，须保留相应审批关卡；自动复核不能冒充人工批准。其他安全的独立工作继续完成。

## 2. 20 个 subagent：固定责任、动态调度

由主 agent 先读取工具能力和现有 `AGENTS.md`；按实际运行环境提供的并行能力尽量用足 20 个 subagent，最大同时 20，主 agent 不计入。若平台上限低于 20，按阶段排队复用，记录实际数量；不要虚构 subagent 命令或声称启动了未实际启动的 agent。不要让 worker 再递归无限生成 agent。并行推理不限预算，SSH、磁盘读写、网络传输由主 agent 限流。

| ID | 子任务 | 主要产物 | 允许范围 |
|---|---|---|---|
| A01 | Git 基线/工作树/公开性审计 | HEAD、分支、脏文件、LFS、tracked/untracked 边界、私密风险 | 只读 |
| A02 | 提交原件与编译闭包 | 提交候选 SHA、PDF/ZIP manifest、TeX/图/bib/模板依赖 | 只读、隔离复制 |
| A03 | 最终模型资产 | E00/P11/P00、I09、A0/S10B/银行/priors 的权威 manifest | 只读、备份 staging |
| A04 | 训练血缘与精确续训 | 训练 pool、step0、online/EMA、resume、R4/R5/P2A 血缘 | 只读 |
| A05 | 评测协议/裁判资产 | tasks/ref/cache/referee、Holdout 分割、评分身份 | 只读 |
| A06 | 论文图表与定量证据 | Fig/Table/Supp → 来源 → 配置 → raw/结果的映射 | 只读 |
| A07 | 实验考古与负结果 | R/V 系列、非最优实验、失败原因和实验 ledger | 只读 |
| A08 | README/AGENTS/Goal 收束 | 现行/历史区分、文档入口提案 | 隔离 worktree 文档 |
| A09 | 组件/方法/复现文档 | 统一方法、训练、部署、评测链接和历史指针 | 隔离 worktree 文档 |
| A10 | 历史文档归档/链接 | 文档重复分类、搬迁映射、断链处理 | 隔离 worktree 文档 |
| A11 | 4090 现场盘点 | df/du、mount、inode、进程、服务、热点、活动保护 | 只读，单主扫描器 |
| A12 | 4090 日志收束 | queue/log/manifest/receipt/失败及恢复事件归档 | staging、只读源 |
| A13 | 4090 清理候选审计 | archives/runs/raw/cache 的逐项候选及证据 | 读共享 inventory，候选清单 |
| A14 | 3060 现场盘点 | Windows/WSL/卷/junction/计划任务/服务、活动保护 | 只读，单主扫描器 |
| A15 | 3060 日志收束 | release、评分、基准、Windows/WSL 日志归档 | staging、只读源 |
| A16 | 3060 清理候选审计 | 缓存、已安装传输包、历史输出重复项 | 读共享 inventory，候选清单 |
| A17 | 跨机器资产备份/验收 | 源→目标 manifest、独立故障域、校验、恢复命令 | 受限复制，不删 |
| A18 | 归档与维护工具/测试 | 复用现有工具，补 dry-run/receipt/verify/restore 缺口 | 隔离 worktree 代码 |
| A19 | 独立安全复核 | 路径、服务、消费者、重复证明、备份独立性、删除审批状态 | 只读，独立于 A13/16 |
| A20 | 独立总验收/复现审计 | 对最终产物、数据合同、测试和前后磁盘账做反查 | 只读，独立于作者 |

### 2.1 协作协议

- 主 agent 是唯一集成者和最终删除执行控制者。所有 worker 的默认权限为只读或指定 staging/worktree；A13/A16 绝不直接删，A19 不与候选生成者合一。备份写入由 A17 持有互斥锁；两机实际清理由主 agent 分主机串行调度，清理过程中不运行针对同一区域的备份/变更。
- 每个 agent 有明确 owned paths 和输出接口，禁止多 agent 在同一工作区同时修改同一个文件。A08/09/10/18 使用独立 worktree 或 patch；主 agent 逐文件合并。禁止 blanket staging；保护已有本地修改。
- 单台机器只允许一个深度文件树扫描器；其结果供其他 agent 离线处理。同一文件 SHA 只在必要时重算，活动数据禁止重 hash；同机只开一条主要归档/传输流水线，按 SSD/HDD 负载、I/O 延迟、空余容量限速。可用 `nice`/`ionice`（支持时）或 Windows 低优先级，限制并发和临时空间。不能为验证一次备份把所有冷档在同一盘再完整复制一遍。
- 每个 worker 输出一份简短 Markdown 总结和机器可读 CSV/JSONL（按需要），包括数据来源、证据路径/哈希、事实与推断、无法核实事项、拟议修改、删除候选（仅候选）。有冲突由主 agent 追溯原证据并仲裁，不以多数票决定事实。
- 所有动作使用一个 `session_id`，建议 `post_submission_20261213_<actual_timestamp>`，分层日志保存于私有维护目录（下称 `$AUDIT_ROOT`）；不将其完整日志提交到 public Git。阶段完成时及时回报实际完成量、风险和阻塞，不仅输出下一步计划。

## 3. 分阶段执行与硬门槛

| Phase | 工作 | 准出门槛 |
|---|---|---|
| 0 | 读规则、锁定主机和 Git，启动并行审计 | 基线、活动保护、可用空间、私有目的地均已确认；未确认的机器保持只读 |
| 1 | 提交冻结、资产血缘、两机只读 inventory | 有资产/证据/消费者闭包，有明确 UNKNOWN 清单 |
| 2 | 归档日志与备份重要资产 | SHA256 全量核对、独立副本、恢复抽验、备份 receipt |
| 3 | 整理文档、实验索引和工具 | 权威入口唯一、链接修复、历史语义无损、变更隔离 |
| 4 | 逐项独立审计 + dry-run | 清理计划逐文件批准，活动状态和源/备份 identity 重查 |
| 5 | 实际清理与现场复核 | 逐文件 receipt、前后空间账、服务无扰动、保留资产校验 |
| 6 | 总体验收、私有本地 commit、交付 | 能从入口定位所有重要成果；恢复演练通过；未完成项明确 |

Phase 1~3 可以在独立区域并行；Phase 4/5 不得绕过 2 中的相关备份验收。若 SSH/磁盘/权限/备份目标出问题，停该区域实际写操作，但继续其他任务。不要由于一个机器不可达而放弃整个仓库收束。

## 4. Phase 0：现场基线与保护清单

### Git / 工作站

- 记录 `git status --porcelain=v2`、`git rev-parse HEAD`、分支/upstream、worktree、stash 元信息、submodule/LFS（若有）、远端 URL 的脱敏版本、Git ignore 规则和 tracked/untracked 文件分类。不要在日志输出 token/远端凭据。记录 staged/unstaged/untracked 的独有修改，备份到私有目录；**不能自动 stash、切换现有工作区分支或覆盖未提交成果**。
- 建立独立维护分支/工作树，例如 `maintenance/post-submission-20261213`（仅本地）。保留原工作树。Git bundle 备份有价值的 refs、提交及必要 LFS 实体（bundle 不含未追踪文件/LFS 大对象；另行备份），记录 `git bundle verify`/临时 clone 验收。避免打包 `.git` 中任何不必要敏感信息到共享处。
- 已追踪大文件先做 `git ls-files`/tree/对象大小审计，区分工作树与历史对象。当前树有 43.1 MB 的研究 register CSV、24.7 MB 实验 CSV、若干 10~12 MB 清单/evidence、展示 PPT、报告 PDF、投稿 ZIP 等；按科研用途决定，不因大就删。减少未来重复生成物进入 Git；本轮不重写历史，也不承诺删 tracked 文件能让 `.git` 变小。

### 4090：Linux

轻量身份检查后才进入根目录。例：`hostname`、`pwd`、`findmnt`、`df -B1`、`df -i`、`lsblk`（可用时）、`nvidia-smi --query-gpu=name,uuid,memory.used --format=csv`、进程/子进程树、tmux/screen、相关 systemd/容器/队列、锁和实际 cwd。先读取 `df`/挂载，再对**已验证的 WEAVE 根及显式批准的 WEAVE 专属 release 根**执行 `du -x`、`find -P ... -xdev` 或现有 inventory。对跨挂载及链接目标另行登记，不默认跟随链接。对候选文件使用定向 `lsof`/等效检查，不执行全机极重的递归 `lsof +D`。

### 3060：Windows / WSL

使用 `hostname`、GPU UUID、`Get-Volume`、`Get-PSDrive`、`Get-Disk`（可用时）、`Get-CimInstance Win32_Process` 的必要字段、相关 scheduled task/service、WSL 状态、任务日志以及 reparse point 审计。确认 native Windows 与 WSL 访问的是同一文件还是不同副本；只扫描 WEAVE 项目指定 roots，不自动遍历整 C:/E:/F:/I: 盘。PowerShell 显式检查 `ReparsePoint`/`LinkType`/`Target`；使用 `-LiteralPath`，不递归穿过 junction/symlink。不要将 I: 上指向 F: 的 junction 当第二份备份。

### 共用 inventory 要求

记录 host、root、mount/volume ID、path、canonical path、type、size、allocated bytes（可得时）、mtime、inode/file ID/hardlink count、link target、run/asset role、tracked、active、SHA256（按计划分批）、owner/consumer、backup status、disposition。先做轻量 metadata census，再对关键资产及候选做内容验证，避免把 1 TB 文件全量反复 hash。未知字段填 null/UNKNOWN，不伪造。只收集必要进程信息并脱敏参数中的 secrets；日志不要包含 token、密码、Cookie、私钥或用户无关文件。

## 5. Phase 1：保住投稿、模型和科研证据

### 5.1 投稿采纳资产不是旧 V35 资产

以 `icme2027/ADOPTED_CKPT_AND_RECIPE.md` 和 `FIGURE_PROVENANCE.md` 为定位种子，结合提交原件与原始结果核实。基准仓库登记如下（哈希是待现场验证的预期身份，不等于磁盘已验收）：

| 角色 | 实验臂 / 资产 | 预期 SHA256 / 合同 |
|---|---|---|
| E 主线 | `E00_pixel4_frozen`，2800 updates，EMA β=.994 | `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35` |
| P 均衡 | `P11_dc65_k8`，3500 updates，EMA β=.996 | `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0` |
| P 深重绘 | `P00_b64_frozen`，3500 updates，EMA β=.996 | `cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16` |
| A0 encoder | `runs/a0/a0_encoder_only.pt` | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee`（旧留存记录） |
| S10/S10B | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d`（旧留存记录） |
| 画派银行 | `k8_cnx417_bank.pt` | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` |
| 最终推理 | `P11+I09`，K1 mean + 2B，τ0=.67、λ=.90、w_mul=1.20；P00 K1+4B 深重绘 s=1.35 | 以真实 config、代码、frontier row、论文为准；勿把训练 drop_content 和推理 K1 混淆 |

注意：P11/P00 的 β 是论文登记值，须记录是 online EMA 还是 posthoc EMA，保留生成链。E00/P11/P00 的实际磁盘位置由 run manifest、recipe、trajectory、checkpoint header、文件 SHA 查找，不从名称编造。`runs/bundle_P00/manifest.json` 曾被记录为陈旧；核验 payload 和 manifest 一致性，修复只在新的私有 manifest，不覆盖历史原件。

还要保留 ConvNeXt、VGG、CSD、DINOv2、CLIP、LPIPS、A3 priors、Y16/luma projection、W_stiefel、E raw stats、K8 bank、必要的完整缓存与 source/ref 输入。原 loader 若还读取整个 `ccf_pool_cache.pt` / `cnx_stiefel_cache.pt`，不能先抽取小张量再删完整 cache。S10 scaling 0.18215 与 post_quant_conv 恰好一次，遵守现有实现；不得改变精度、参数、格式以“压缩”已采用权重。

### 5.2 证据矩阵（主文/补充/后续审稿可用）

为每个最终 claim、图、表、消融、Holdout、基线与速度测量建立记录：`claim_id / submitted_location / figure_or_table / source_file / source_sha / raw_artifact_ids / checkpoint_ids / code_commit / config_sha / protocol_id / units / sample_count / limitations / recovery_status`。

必须覆盖：

- Fig.1 前沿和对应 `paper_frontier_final.json`、`build_paper_frontier.py` / `make_figures.py`；Fig.2 架构；Fig.3 定性比较原图；机制图/消融、所有表格、补充及 demo。保留原 SVG/PDF/PNG 和数据源，不能只保留最终截图。
- All750 = 0.8×Cross600 + 0.2×Same150，固定任务与冻结裁判。区分 All750、Cross600、Same150、work-disjoint Holdout-750、Artist-Holdout-750、R5/P2A、山水、新域与 one-shot；保留各自任务数、来源图、参考图、选择规则、评分缓存、代码版本、尺度/单位。不能合并不同 cohort/decoder/口径。
- `eval_protocol/tasks_750.json`、`runs/v6_r2/cache/tasks750_source_features.pt`、`eval_protocol/cache/references_v1_features.pt` 等冻结合同。历史 `docs/experiments/p_2b_aligned_10h_20261212/reconciliation.md` 指出 reference RGB 的 121/150 文件哈希漂移；将冻结特征评测可复现与原 RGB 身份可复现明确分开。寻找缺失原件/清单，但不重新编码特征覆盖旧裁判、也不假称已恢复。
- 逐任务 eval JSON/CSV、raw RGB/latents、PNG、VLM 输入/响应/评分、失败任务、重试记录、统计脚本、bootstrap seed/cluster，至少保存独有证据或无损归档。外部基线保留协议差异和缺失任务数。
- 3060 benchmark 保留 B1/B4、warm/cold、计时边界、GPU/精度、真实计算图、NFE、raw 和 profiling。最终文档引用同计算图测速的情况如实登记，不补造 P11 独立测速。
- 最新仓库中的匹配内容数值、工作点及论文可能有版本差异，例如采纳说明/图来源登记 +18.43 pp，而不同旧报告/稿件可能有其他结果。**以实际已投稿字节为准，不为追求一致覆盖原始数据或改稿**；记录差异的来源、适用版本和可能原因。

### 5.3 训练、历史研究、负结果闭包

- V35 原始 E/P selected EMA、V22 clean teacher、Pool C、V18 latent/structure/luma cache、V32 Stiefel/Q32、4400 核心训练数据和 5000 候选池、训练配置/源码/manifest 均属于历史复现资产；不能因为最终论文换 P11 就废弃 V35。
- `P2A` 的 `pool_V22_clean.pt` 与 canonical V35 同名但历史记录中 SHA 不同（`5030b680…` vs `d572da49…`），必须保留独立谱系；同名、大小接近、模型结构相同都不是去重依据。
- 对 E00、P00、P11 及 2B 对照、R4/R5/R6、小 batch/paired seeds、SWD、early-stop/internal probe、P3/P4、Shan-shui、One-shot、重要负结果，保留最小**完整**科学闭包：原始 config、解析后 request、seed、step0、样本/采样 manifest、源码快照、raw/结果/图、日志、checkpoint 和已存在的完整续训状态。精确恢复所需 optimizer/scaler/RNG/sampler 与仅 EMA 推理权重严格区分。
- P00/P11 的 online trajectory 与 posthoc EMA input step 列表、β、派生脚本和输出身份为必保。早停研究可能依赖密集 checkpoint 与 probe 特征，不能按“只留 best/latest”批量裁剪。负结果保留可证明其失败的原始证据；不以未录用或分数低为删除依据。
- 原始 WikiArt、训练及评测图、holdout 清单、山水数据与其合法获取/授权记录保护；工作站 J: 原图及 junction 仅作已记录位置，现场确认；不触及其他项目的数据集。可重下权重也需评估固定 revision、许可证、来源 SHA、离线复现需求；没有确认的替代品仍保护。

## 6. Phase 2：重要资产备份与日志归档

### 6.1 先复用旧备份，不盲目重复搬运

现有 `docs/training/BACKUP_PLAN_20261209.md` 记录：

- 工作站 `G:\WEAVE\backups\training_v35_20261209\payload`：7,113 项、5,801,832,416 B，旧校验通过。
- 工作站 `G:\WEAVE\backups\retest_r5_20261209`：P00/P04/E00/E01 完整恢复选择；注意其命名未必就是 12-13 最终权重。
- 3060 `F:\WEAVE\backups\training_v35_20261210`：7,119 项、10,189,586,679 B，旧 SHA 验收通过；`I:\Latent_Style\WEAVE\backups\training_v35_20261210` 是同一 F: 物理副本的 junction，不是第二份。
- 旧的 `E:\WEAVE_COLD_ARCHIVE_20261210\WEAVE_TRAINING_BACKUP_20261209` 被记录为不同、未验收的旧树，不能把它计为合格备份。
- 旧备份有明确缺口：裁判 CSD/DINO/CLIP 未纳入 V35 训练包；历史 4090 源码非逐文件 SHA、上游 V20 bank 缺失等。**不要将旧训练包称作全仓/投稿完整备份。**

新备份应建立增量索引，从已有验证副本复用确实匹配的对象，仅为新资产和缺失闭包补齐副本。对拟删除项重新核实其独立目标 hash/当前可读性；旧验收不是永久删除许可证。

### 6.2 备份分层与最少恢复要求

| 层级 | 内容 | 留存要求 |
|---|---|---|
| P0 冻结提交包 | 实际上传 PDF、ZIP、回执（私有）、提交源码、图表、最终证据、Git refs/LFS 所需对象 | 至少两个独立故障域的已校验副本，实际提交原件永不覆盖 |
| P1 最终模型/评测 | E00/P11/P00、A0/S10、bank/priors、配置/推理源码、必要数据及裁判 | 工作副本 + 至少一份独立验证备份；另有能力时加第三份 |
| P2 训练血缘/研究 | 旧 V35/R4/R5/P2A、密集 trajectory、resume、消融、失败记录、缓存血缘与逐任务 evidence | 无损保留；可冷热分层，但独有内容不得因磁盘压力舍弃 |
| P3 可再生产物 | 构建缓存、已验证传输副本、已验证临时输出 | 记录依赖与再生方法，符合 Phase 4 才释放 |

独立故障域至少是不同物理设备，重要 P0 优先跨主机并可有离线副本；同盘 hardlink、junction、同一对象的不同路径、同盘 ZIP 均不是独立备份。选择实际已有且授权的私有存储（优先工作站独立数据盘及 3060 F: HDD/其他经确认目标）；不要擅自将资产传往公有云或第三方。先核剩余容量、保留余量、估算真实临时空间及传输负载。容量不足则优先 P0/P1，继续维护，不删除尚未备份的 P2。

每个备份有清晰 `manifest.jsonl`、`SHA256SUMS` 或等价跨平台校验、源路径→目标路径映射、原始文件大小、文件身份、来源 run、依赖/角色、备份时间、工具版本和 verifier receipt。大树可以分块/无损压缩（tar/zstd 或 zip，支持时），不要求为了形式将 TB 级目录整包；不要在小系统盘生成整树临时压缩包。归档须保留相对路径、必要权限和链接语义，防路径穿越；checkpoint 只处理可信来源，避免用不受信任 pickle 加载。

传输采用 copy→校验→原子标记完成，不用跨盘 `move` 替代；保留中断态 `.partial`，可续传并单独登记。严禁 mirror/delete 式同步导致源/备份同时删除。对于非内容重复但可压缩的历史 raw/日志，用无损归档并做逐文件恢复 hash 核验；禁止 JPEG 重编码、latent 降精度、仅汇总指标后丢掉 raw，或删除独有失败图。

恢复演练在独立临时目录（非原路径）：

1. 验证 P0 PDF/ZIP 字节 hash，ZIP CRC/成员数、源码及图/bib/模板闭包，Git bundle verify 并测试 clone，若有 LFS 核验实际 payload。
2. 恢复 E00/P11/P00 各权重、配置、decoder、encoder、bank/priors；CPU 安全加载检查 state_dict key/shape/dtype、必要资产闭包；仅执行资源允许的 CPU smoke，不要求 GPU 重跑。
3. 从备份恢复至少一个关键 paired/online/EMA 实验和一个非最优或失败实验的 config/log/metrics/raw 样本；核对 bytes/hash、可读性和关联。
4. 用已有 raw/eval 记录做 CPU 指标汇总重算，核固定任务身份、750/600/150、百分数 vs 比例、关键结果与论文的版本关系。不能仅因旧 CSV 存在便声称精确复现训练。
5. 明确记录：文件恢复通过 / 推理 smoke 通过 / CPU 指标重算通过 / 未做 GPU 复现 / 缺失历史血缘。各等级不混为一谈。

### 6.3 双机日志收束

针对 4090 的 `runs/`、`exp/WEAVE_4090_24H_20261210`、`archives/workspace_consolidated_20261210`、`_workspace_archive`、各已知 WEAVE release/queue 根；3060 的 WEAVE 本地 release、Windows/WSL 的 WEAVE 训练/评测队列和历史 transfer roots（均以实时发现为准）：

- 收集每个 run 的 stdout/stderr、launcher、resolved config、queue state、exit code、进度/heartbeat、train loss、timing、eval、profile、checkpoint manifest、安装 receipt、环境 snapshot、错误与重试日志。归档按 `host / experiment_family / run_id / attempt_id / artifact_type` 组织，保留原始相对路径及 hash。
- 识别 queued/running/done/failed/aborted/unknown 状态。DONE 要有 exit+产物验收；不能用日志停止或目录 mtime 推断成功。对分裂 attempt 保留原始日志，注明重启、断点恢复、异常和后续关联。
- 活动日志不搬动，登记观察时间与当前定位。可读取静态 snapshot（标截止位置/时间，不宣称完整）；停止写入的日志才做完整无损压缩/归档。
- 将本轮 `run_index.csv` 与已有 `docs/exp/EXPERIMENT_LEDGER.md`、`WEAVE_RESEARCH_REGISTER_20261209.csv`、`WEAVE_EXPERIMENTS_20261209.csv`、`docs/performance/MASTER_LEDGER.md` 连接。先检查 schema 和重叠，按 `run_id + attempt + protocol + ckpt_sha` 等实际键去重索引，不把跨协议结果合并。旧大 CSV 可保持冻结证据，新的权威台账引用它们，不再复制整份作为新正文。
- 避免把路径、命令环境和敏感标识泄露到 public。完整原始日志仅在私有备份；公开候选文档只保留必要、脱敏的内容。

## 7. Phase 3：仓库文档和组织结构收束

目标是减少入口、降低查找成本，不是追求目录数或 Markdown 文件数最低。现有 `docs/` 按组件分区的结构有价值，延续而非整体推倒重来。每类只设一个现行权威入口，旧版保持有时间戳的历史快照，能通过链接找到证据。

### 7.1 建议的逻辑导航（可就地复用既有文件）

```text
README.md                         # 当前项目简洁入口，公开同步前需双盲审查
AGENTS.md                         # 稳定工程规则 + 当前维护状态（移除过时排队指令的权威性）
INSTALL.md / REPRODUCE.md         # 环境安装 / 分层复现入口
.agent_goal.md                    # 投稿后维护目标；完成后标记 CLOSED 或残留问题
CHANGELOG.md / CITATION.cff       # 分别检查历史版本和引用；不提前宣传未发表论文
icme2027/                         # 提交内容冻结，禁止重写原件
src/ / configs/ / deploy/         # 活跃实现、配置和部署入口
exp/ / tools/                     # 历史研究原件及兼容入口，带索引
runs/ / deliver/ / backups/       # 工作产物、交付/权重、旧备份，按 manifest 找

docs/README.md                    # 唯一总导航
  method/ + model/ + components   # 延续现有 E/P/conditioning/decoder 权威合同
  reproduction/                   # 资产、评测、运行、恢复入口
  training/                       # 训练与谱系、现有 retention/backup 权威入口
  exp/ + performance/ + ablation/ # 实验台账、最新结果、原始证据和否定结论
  engineering/                    # 运维、维护总览和工具说明
  archive/                        # 过去版本和不再活跃的计划/快照
```

不要求真实目录名与示意完全相同，不新建重复 `components/` 树。优先利用 `docs/{e-core,p-core,conditioning,decoder,model,system}` 现有组件入口，重复文档通过相对链接和简短历史状态说明处理。

### 7.2 具体整理要求

- README：一句话定位闭集/画派条件双核系统；区别 HELIOS 投稿冻结版本、V35 historical production 与后续开发；简洁列代码入口、安装、推理、复现、资产清单、实验入口。不要把所有 20 个版本、全部数字堆到根 README；审稿期内涉及 HELIOS 名称及稿件关联的更新只在私有工作树。
- AGENTS：分离永久工程规范（S10、路径、评测协议、CPU/GPU 约束、并发、保护工作树）和易过时状态。将早期 PRISM/V19/V26/V35 内容保持为历史引用，不让它们作为现行执行指令；不要移除关键经验/失败模式。旧 `.agent_goal.md` 中 3060 排队/4090 只读/ETA 等任务指令标历史结束或待验，避免 agent 误重启训练。保存原文历史位置。
- `docs/README.md` 统一总导航；方法、组件、部署、训练、复现、性能、实验/负结果、工程各有唯一现行入口。对旧快照显示 `HISTORICAL / SUPERSEDED / FROZEN / MISSING / ACTIVE / VERIFIED` 等状态、适用版本和权威 successor。
- `docs/reproduction/ASSET_MANIFEST.md` 增加明确的提交版私有 manifest 指针（不泄漏文件）；保留 V35 快照和原 hash。`docs/training/BACKUP_PLAN_20261209.md`、`CLEANUP_AND_RETENTION_20261209.md`、`docs/exp/WEAVE_CLEANUP_PROGRESS_20261210.md` 已经承担不同职责，维持它们的历史验收，添加明确新的权威维护索引或增补章节，不另开多份互相复制的进度报告。
- 研究文档按问题/机制/最终结论组织，历史按版本/日期，失败与未完成分开。将所有“最新”改为有证据的版本与日期；不要删除旧数字或把最新数字覆盖到旧实验叙述。
- 根 `CLEAVE_R5.1_SCRATCH_4090_16H.md`、`cleanup.md`、`.tmp_r5_resume.sh`、`tmp_holdout_copy.tsv`、`tmp_holdout_ids.txt`、`.chart-data-*`、`.gradio`、TeX `.nav/.snm/.toc`、`tmp/` 等优先审计：是否唯一原始数据、是否被脚本使用、是否属于提交图源或日志。确认历史文档可归档则留指针；只有经证据证明的临时产物才停止跟踪/清理，并补精确 ignore 规则。不得一刀切 `tmp/`、`runs/`、`*.json` 或 `*.pt`。
- 对 Markdown、配置、import、代码运行时资源、脚本及文档引用建立 inbound/outbound link map。重命名历史文件用 `git mv`（仅独立 worktree），更新引用或留小指针；保留历史根路径 shim。先查看实际消费者再移动，禁止大规模格式化、全局 HELIOS/CLEAVE 替换或把历史项目名改成新品牌。
- 私有实验 ledger 和运维原始 JSONL 不一律放 Git；Git 追踪最小可读索引和 schema/工具，完整证据外置并给可恢复 manifest。对于现存大 CSV/图/PDF 可做专门审计，不在本次删除科学原件。任何拟迁移到 LFS 的方案另列，避免历史重写与额外公开资产。

### 7.3 维护工具与回归测试

优先复用已有脚本，只有真正缺少安全能力才小范围增补 `src/infra/cleanup/` / `scripts/maintenance/`。所有新增执行脚本默认 dry-run，明确 `--execute` 或 `-Execute`、plan hash、host/root ID、session ID 和可追加 receipt；同一 plan 重跑幂等，已删除项只报告而不累计。脚本需对 symlink/junction/hardlink、越界路径、活动锁、文件变化、备份 mismatch、权限拒绝、磁盘不足和断点续传给出测试。

运行现有 CPU 测试：`tests/test_markdown_links.py`、`tests/test_no_absolute_paths.py`、`tests/test_paths.py`、`tests/test_72_cleanup_smoke.py`、`tests/test_r4_assets.py`（按环境选取，先读测试内容，避免触发重任务）。新增工具在临时假目录做删除和恢复单元测试，包括危险路径、拒绝和重复执行。可运行相关配置解析/静态 import smoke；记录命令、版本、通过/失败/跳过及原因，不为通过测试删断言、不以过时环境为借口吞失败。对论文冻结路径运行 `git diff --name-only` 和 SHA 检查，确保未被修改。

## 8. Phase 4：清理决策树及双机重点

### 8.1 五类资产处置

| disposition | 行为 |
|---|---|
| `PROTECTED_HOT` | 保留在当前路径（活跃任务、最终模型/裁判、必要科学 cache、服务依赖、提交原件） |
| `ARCHIVE_VERIFIED` | 独有科研产物无损归档；默认保留原副本，只有旧策略允许且本轮已验收独立备份及消费者迁移时才考虑释放原位置 |
| `DELETE_EXACT_DUPLICATE` | 文件 SHA256 + size 相等、语义/消费者验证、保留指定 canonical 与独立备份后，明确冗余副本可删除 |
| `DELETE_REGENERABLE` | 纯临时/构建/下载缓存或已安装传输包，证明无活动消费者、可再生或完整解包等价，并获准后删除 |
| `HOLD_UNKNOWN` | 不确定、缺证据、不可达、有损压缩/删减、唯一原件、人工审批未完成，一律保留 |

不能以同名、mtime、相同模型架构、同一个 run 的早期 step、已经有 eval.json、目录包含 `archive`/`backup`/`tmp` 等作为删除证据。相同 hash 也不自动授权删：两个不同用途的恢复包可能需要各自副本，运行代码可能依赖路径；硬链接删除一个名字不一定释放物理空间。文件系统支持 reflink/NTFS hardlink 等可做实验性无损方案评估，但不对活跃路径自动替换，也不引入共享可写状态。

### 8.2 4090：优先审计最重目录（数字为 12-11 历史盘点）

`docs/exp/WEAVE_4090_STORAGE_DECISION_20261211.md` 当时记录 WEAVE 约 939 GiB，Workspace 空闲约 997 GB，overlay 根盘约 54.5 GB 可用。重新测量后再给出实际空间账。

| 历史目录 | 旧规模 | 本轮处理 |
|---|---:|---|
| `archives/workspace_consolidated_20261210` | 476.2 GiB | 最大审核池，按快照逐文件 manifest、代码/运行结果分开；仅释放真正等价且非依赖的冗余 |
| `_workspace_archive` | 73.0 GiB | 含 WEAVE_VAE/WEAVE_24H 历史快照，查清模型/缓存、队列和 symlink lineage |
| `runs/` | 293.5 GiB | 按 run/attempt/ckpt/protocol，逐项分类，不能只保留最后 ckpt |
| `runs/v35_final/raw` | 135.3 GiB（已含于 runs） | 旧盘点 2,046 batch/242 臂；raw 含 RGB+task IDs+z_final，eval JSON 不等价；独有 raw 原则上全保留，可做无损归档 |
| `exp/WEAVE_4090_24H_20261210` | 78.9 GiB | 旧盘点当时活动，需核现在队列、服务、消费者与结果，不能因投稿完成推断任务停止 |
| `backups/`、`datasets/`、`deliver/` | 9.54 GiB / 7.79 GiB / 小型交付树 | 保护性数据；先验证独立备份，禁止为腾空间清空 |

注意：前两项合计约 549.3 GiB 是**审查池而非可回收量**。R6.3、R6.1、R4、paired/small-batch、R5/P2A 归档可能共享源码但含不同训练轨迹和数据；逐文件比对不能只比源码树。旧 12-09 R4 step 200/400 resume 和 V28 周期 EMA 已登记删除，不重复计入。共享 `/root/.cache/torch/inductor`、`/root/Workspace/.inductor_cache`、`WEAVE_VAE/eval_cache` 等可能服务 DiT/山水或裁判，默认保护；禁止全局清理。

可优先实际释放的对象：已关闭的 WEAVE 专属 build/pytest/编译临时缓存（真实可再生）、完成后且有完整目标校验的 staging/transfer 副本、无消费者的字节级重复日志/报告/打包副本、私有独立 worktree 中证明可重建的临时输出。对于历史科学资产，主要收益来自明确无损归档和真正重复项，不要求为了达到预设 GB 数字做有损裁剪。

### 8.3 3060：按物理卷与 release 处理

- 首先检查当前 Windows/WSL 的 WEAVE 活跃 release、计划任务、互操作、队列锁、评分 worker、模型服务、磁盘空间；旧 `I:\Latent_Style\WEAVE`、`I:\Latent_Style\eval_cache\hf`、F: HDD 等仅为定位线索。
- 复用 `clean_3060.ps1` 和 `clean_3060_small_transfers.ps1` 的安全思想：解析真实路径、拒绝 reparse point、核活动消费者、尺寸/mtime、安装回执和解包成员，逐项 receipt。检查当前脚本参数和现行规则，不直接复用旧执行清单。
- 历史记录已回收 pip/pytest 缓存、已安装 tar/payload 及临时 benchmark PNG/torchinductor，不能重复计入；本轮只清理项目专属、确认非活跃且可再生的缓存。全局 Python/Conda/HF/Torch 权重缓存不删；旧 Windows 临时路径若非 WEAVE 专属，留作建议，不直接清理。
- 保留所有关键 3060 benchmark raw、B1/B4 timing、失败安装/运行日志、配对 seed ablation、Holdout 评分、trained exports、配置/manifest；查日志是否已安全回收至工作站/私有冷档，消除多个重复转移副本。
- I: 指向 F: 的备份 junction 只登记链接，不跟随删除，不当作两个物理副本。WSL 与 Windows 同一路径要合并身份。对 NTFS hardlinks 用 file ID/link count 或等效工具判断。确认 F: 备份真实可恢复后，才允许处置 I:/E: 上已证明冗余的传输包，不能把未验收冷档当作可靠副本。

### 8.4 删除计划 schema（每项必须可审计）

`delete_plan.jsonl` 每条至少含：

```json
{
  "candidate_id": "unique-id",
  "session_id": "current-session",
  "host_id": "verified-host",
  "root_id": "verified-project-root",
  "volume_id": "actual-volume",
  "path": "absolute-literal-path",
  "canonical_path": "resolved-path-within-authorized-root",
  "type": "regular_file",
  "size_bytes": 0,
  "allocated_bytes": null,
  "mtime_ns_or_utc": "recorded-value",
  "file_id": "inode-or-ntfs-file-id",
  "sha256": "actual-source-sha",
  "disposition": "DELETE_EXACT_DUPLICATE",
  "reason": "specific-evidence-not-filename",
  "consumer_audit": "evidence-id",
  "protected_check": "pass",
  "canonical_retained_asset": "asset-id",
  "independent_backup_receipt": "receipt-id",
  "restore_test": "pass-or-appropriate-not-applicable",
  "reviewed_by": "independent-reviewer",
  "approval": "authorized-safe-cleanup-or-required-human-approval",
  "decision": "APPROVED"
}
```

对可再生缓存，canonical/backup 字段可明确 `not_applicable` 并说明精确再生方法和为什么不是科学证据；不能用空字段绕过审计。无完整证据的计划行不得转为 APPROVED。生成排序稳定的 plan hash，记录独立审阅 A19 的签名/证据。Dry-run 统计**逻辑候选字节**、估算独占分配空间、按卷类别分组，不能把它当实测回收。

## 9. Phase 5：实际清理的事务式执行

1. 主 agent 确认目标 host/volume/root、plan SHA、备份 receipt、独立审阅结果及必要人工审批。先对少量明确可再生的文件执行 canary；复查进程、日志、磁盘及依赖后扩大到批准批次。
2. 对每个文件紧邻删除时重新核实：绝对 canonical path 在授权 root 内（按路径组件判断，非字符串前缀）、不是目录/链接/reparse、file ID/size/mtime/hash 与计划一致、没有打开句柄/活动消费者、保留副本/独立备份可读。如果不能安全防路径变更或验证活动状态，跳过，不降低校验。
3. 使用显式 allowlist 的单文件删除，不展开通配符，不沿链接删除目标，不根据父目录名称执行批量递归。Linux 可使用已验证的安全文件 API，Windows `-LiteralPath` 并复核句柄/链接；空目录只有确认无引用且逐级为空才考虑清理。可采用同盘 quarantine 做短期回滚，但需说明它不释放物理磁盘；最终释放必须单独记录。
4. 每个候选追加 `delete_receipt.jsonl`：状态 `DELETED / SKIPPED_CHANGED / SKIPPED_ACTIVE / ALREADY_ABSENT / FAILED / QUARANTINED / BLOCKED`、时间、host/volume/path、实际字节、前后身份、plan hash、备份证据、错误原因。失败即停该批并复核，不自动扩大权限；断点重跑不重复统计。
5. 每批后确认相关服务、任务、日志、release、模型和科学 cache 的 protected canary 未变化；检查 mount free、inode、文件数量。若异常立即停止该主机清理，执行已验证恢复步骤，保留 incident receipt。
6. 最终按每个卷记录 `before_free / after_free / net_free_change / confirmed_logical_deleted / estimated_allocated_reclaimed / quarantined_bytes / copied_bytes / concurrent_growth`。物理回收以测量为准，逻辑字节与空间变化分开。不要把归档复制/压缩、hardlink 删除、目录移位或旧回执相加成新回收量。

**不设置硬性回收目标。** 最大化经证据批准的安全回收，优先解决实际空间压力；如果唯一科学资产占据大量磁盘且无冷存容量，报告阻塞和所需容量，而不是删实验成果。目标是长期可恢复，而不是盘面数字漂亮。

## 10. Phase 6：交付物、验收与结束条件

建议私有工作区最终产物如下，可根据真实现有路径调整；不要重复建台账。将大原始 inventory/receipt 保存在私有 `$AUDIT_ROOT`，仓库中仅保留可审阅的简洁文档和不泄露敏感资产的索引。以下是产物合同，不是预先声称存在的文件。

```text
$AUDIT_ROOT/
  SUMMARY.md                     # 结果先行，一页结论和残留风险
  baseline/                      # HEAD/工作树/主机/卷/活动保护/旧备份验收
  submission/                    # P0 实际投稿字节、源/图/证据闭包及版本差异
  manifests/
    asset_registry.jsonl         # 资产身份、用途、消费者、位置及状态
    claim_evidence.csv           # 论文 claim -> 原始证据与恢复状态
    run_index.csv                # 主机/实验/attempt/协议/ckpt/日志映射
    missing_and_unknown.csv      # 缺失、未知、人工批准项
  hosts/{4090,3060}/             # 每机 inventory、活动保护、空间前后账
  backups/                       # manifest、receipt、独立故障域与恢复测试
  logs/                          # 原始日志归档索引与 run 映射
  cleanup/                       # per-host plan、dryrun、review、receipt、rollback
  verification/                  # 测试、恢复、保护项及差异验收
  GIT_CHANGES.md                 # 本地分支/commit/diffstat、尚未同步原因
```

仓库内可新增/更新一个维护导航，例如 `docs/engineering/POST_SUBMISSION_CLOSURE.md`（私有本地版本），指向现有 backup/retention/progress 权威文档和外部私有 receipt 目录。不要把 CMT 论文号、投稿回执、身份、原始服务器日志、备份绝对路径硬塞进 public README。若现有单一进度页更适合，增补即可。

### 最终验收 checklist（必须逐条给证据）

- [ ] 已确认或明确标记无法确认 CMT 提交原始 PDF/ZIP 的实际 SHA；全部合理候选被冻结，原始稿件与结果没有被修改。
- [ ] E00/P11/P00、A0/S10B、必要 bank/priors、裁判及关键配置在独立备份上验证，旧 V35/R5/P2A 等独有血缘受保护；遗漏列明。
- [ ] 关键论文 claim、定性图、主表、消融、holdout、速度、VLM 与 demo 能追溯至 raw/配置/权重/协议；已知 reference RGB 漂移和版本差异未被掩盖。
- [ ] 4090 与 3060 都完成可达范围内的实际盘点，活动服务未干扰；不可达主机或目录明确标注，未执行不冒充完成。
- [ ] 两机静态日志无损归档、原始索引及恢复路径可用；活动日志保持原位并记录状态。
- [ ] 所有实际删除都有逐项 plan/独立 review/receipt，所有独有科学资产保留或按已批准规则归档，备份可恢复；无未知项被误删。
- [ ] 每卷空间前后账与删除字节独立列出；不重复计算旧清理量、硬链接或归档池。
- [ ] 权威导航、AGENTS 当前规则、复现入口、旧版标识及实验 ledger 统一；链接/路径和维护脚本 CPU 测试通过或如实列阻塞。
- [ ] 本地原工作区修改未丢失；独立维护分支有按主题的最小 commit，未推送 public、未修改仓库可见性、未合并 main。
- [ ] 最终报告列所有未完成、未验收、未删除及需用户决策事项；不虚报已收束、已复现、已备份或已释放空间。

### 最终向用户报告的格式

先给结果，不要堆数十页过程日志。建议正文 1~2 页：

1. **结论**：完成/部分完成，20 agent 实际使用情况，提交资产冻结状态，文档收束和双机清理完成情况。
2. **空间账**：每台机器每个相关卷，before/after/free delta/实际删除逻辑 GiB/备份新增 GiB/保护或暂缓 GiB。列最大的 5 项安全收益，不报预估为实测。
3. **备份与恢复**：最终模型/投稿/评测/训练、独立副本数量、校验通过情况、恢复演练结果，明确剩余缺口。
4. **仓库改动**：新权威入口、归档数量、修复断链/测试结果、本地 commit hash 与未公开原因。
5. **剩余风险/需要用户决策**：仅保留真正阻塞的项，例如唯一历史原件太大、原上传 ZIP 未定位、SSH 不可达、需额外私有冷存、公开仓库匿名风险。每项给出必要条件与安全后续动作。

完成标准是：**在可达且授权的范围内实际完成安全整理、归档、备份验证与磁盘清理，并有证据证明；用户打开权威入口即可找到最终 HELIOS、历史 WEAVE 研究资产及恢复命令，不需要再次进行全仓考古。** 不以计划写完、agent 全部返回、生成大量新 Markdown、追求某个空间回收指标来代替验收。

---

### 基线来源（仅用于执行定位）

- 仓库： https://github.com/KiritoFD/WEAVE
- 读取的基线： https://github.com/KiritoFD/WEAVE/tree/731b61f0e9da27f3173399d6d76d2a7e27bd884d
- 提交资产登记： `icme2027/ADOPTED_CKPT_AND_RECIPE.md`、`icme2027/FIGURE_PROVENANCE.md`
- 旧备份及留存： `docs/training/BACKUP_PLAN_20261209.md`、`docs/training/CLEANUP_AND_RETENTION_20261209.md`
- 旧磁盘盘点： `docs/exp/WEAVE_4090_STORAGE_DECISION_20261211.md`、`docs/engineering/PROJECT_CLOSURE.md`
- 协议边界： `docs/experiments/p_2b_aligned_10h_20261212/reconciliation.md`

本任务书基于可读 GitHub 树及上述重点文档制定，未连接两台 SSH 主机，未核验实际提交 ZIP 的字节，未实施删除或备份。执行者必须现场复核；历史数字仅作定位，不能直接用于删除计划或完成报告。
