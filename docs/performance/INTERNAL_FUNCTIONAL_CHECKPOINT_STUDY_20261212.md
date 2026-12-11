# Checkpoint 动力学与功能探针

本补充报告接续 [E/P 内部早停信号探索](EARLY_STOP_INTERNAL_SIGNALS_20261212.md)，集中回答 P-Core 后期质量回退是否能由特定模块变化解释，以及如何检查既有 checkpoint 平均与条件响应。它是 2026-12-12 的单轨迹探索，不能作为新的自动早停规则或论文质量结果。

## 可验证结论

P05 online 的 All750 BSS 在 3000 步为 `.642151`，到 3500 步为 `.630657`，下降 `.011494`；同期 DINO-C 从 `.588042` 升至 `.590932`，DINO-S 从 `.578447` 降至 `.576564`，CSD Top-1 从 `.7480` 降至 `.7187`，Ukiyo-e Top-1 从 `.5000` 降至 `.4667`。因此质量变化不是单一轴同步饱和。P00 在 `s=1.00` 也于 3000 步取得 `.642558`，3500 步为 `.638533`，但 `s=1.25` 的 BSS 同期从 `.622870` 升至 `.629732`， checkpoint 选择必须保留强度敏感性。

对 E01、E06、P00、P05 的 130 个 online 快照作了 CPU 参数分析。所有权重都按 online manifest 的大小、SHA、张量名/形状/dtype 与有限值校验。输出有 3,814 条互斥模块记录和 230 个 500 更新窗口摘要；分析读取最多 2 个 CPU 线程，耗时 70.73 秒墙钟、125.84 秒 CPU，峰值 RSS 2.06 GiB，CUDA 未初始化。

P05 的 3000→3500 步整体 500 步路径效率由 `.4892` 升到 `.4975`，相邻更新方向的内部余弦均值由 `.0061` 升至 `.0267`，相对净位移/LR 从 `.04795` 降至 `.02419`。模块间仍不同步：`dino_proj` 路径效率 `.585→.578`，`mid2.film` `.693→.666`，`enc32.film` `.476→.466`，而 `out_conv` `.681→.684`。P00 同期 `mid2.film` `.577→.616`、`out_conv` `.570→.552`。这不支持一个孤立条件模块解释 P05 的评分回退；参数路径也不是梯度冲突或质量因果证据。完整窗口、公式和文件身份见 [逐层动力学摘要](data/internal_function_20261212/layers/summary.json)、[500 步窗口表](data/internal_function_20261212/layers/module_windows500.csv)、[逐检查点表](data/internal_function_20261212/layers/module_dynamics.csv)。

只从 P05 同一 online 轨迹构造了 7 个独立候选，源检查点保持不变：2800–3200 SWA、3000–3500 SWA、`cond_mlp`/`dino_proj`/`mid1+mid2 FiLM`/`mid1+mid2 SPADE` 从 3500 回退到 3000，以及 3000/3500 全局 0.5 插值。7 份约 1.247 GB 的张量在 CPU 重载后通过 schema、finite 和 SHA 检查，逐项登记了准确来源步数。候选清单为 [candidate_manifest.json](data/internal_function_20261212/candidates/candidate_manifest.json)，SHA-256 `3854f6fc80bc037302c580b7e481b16f2a1698bd6a734f0a83a8e5326f4b409b`。所有候选均为 `UNEVALUATED`，没有 forward、生成、裁判评分或质量收益主张。

## 功能探针状态与合同

原功能探针 `functional/probe.py` 的结果已标为**合成向量插值诊断**，不代表生产 K8 条件。独立代码复核确认，训练在 `src/train/core/p_core.py` 中按 `rand < .75` 在与latent/布局同索引的源 exemplar `u_ex` 与 `tid` 指定目标类别的K8子风格 `u_sub` 间二选一，从不做 75/25 向量插值；原探针还混用了非目标类别的源 latent 与目标风格标签。因此其数值只描述该合成输入下的速度场响应，不能用于解释生产条件的质量或作为早停信号。正式复现实验改用 `functional/production_probe.py`：每种风格选一条本类 core 训练 latent，固定同一 source latent、noise、tau、Q32/Y16 和目标 style ID，并分别评估合法的 source exemplar 与目标 K8 substyle 两种分支；不混合 Pool C。该十行面板均衡分支，不复刻生产中 75/25 的采样频率，也不是留出集。

旧的合成面板为每个 checkpoint 执行 9 次速度场前向。有效生产合同面板只保留完整条件、null-style、Q32关闭、Y16关闭和 `Δt=.01` 局部流场扰动，共 5 次前向；这些都是诊断输入下的 CPU 速度场计算，不含图像质量指标。`null_layout` 会同时屏蔽 Q32/Y16 并改变全局条件标志，因此只能解释为联合 content-path ablation；Q32 与 Y16 的分离读数来自另外两个独立关闭开关。流场变化是固定诊断点的局部变化，不是积分误差估计。

原合成面板在 tmux `weave_p05_functional_probe_v2_20261212` 完成，前向阶段墙钟 163.54 秒、CPU 时间 360.98 秒、峰值 RSS 1.03 GiB，CUDA 未初始化，线程数为 2；但其输入合同错误，以下数值只作为合成插值压力诊断保存。P05 step 3000、3500 权重 SHA 分别为 `95934da2…`、`40cec338…`，contract SHA 相同。修正合同下的配对比较见本报告末节，不沿用原合成面板数值声称生产条件响应。

原面板的五个 self/core 样本在各目标风格上各一例，另给风格0、4各加入一个 Pool-C 样本；因此跨全部 21 行求均值会对风格0、4双倍加权，并混合两类输入。目标 tau 固定在 `.2/.5/.8`。该旧面板不是均衡五风格总体，也不是独立留出集。

旧面板总体响应均值 null-style 为 `.04802/.04747`，Q32关闭为 `.18592/.19630`，Y16关闭为 `.11328/.11507`，联合关闭内容路径为 `.19657/.20177`，PHuber 训练桥诊断为 `.76598/.76254`。这些总均值按 21 行加权，混合了 15 个 self/core 与 6 个 Pool-C 样本。其 tau 分桶也为每 tau n=7（5 self/core + 2 Pool-C），并非五风格等权。自风格 core 子集每 tau n=5 的 null-style 均值在 3000→3500 分别为 `.05886→.05813`、`.04121→.04119`、`.04521→.04358`；Q32关闭为 `.18913→.20501`、`.18748→.19712`、`.13804→.14493`；Y16关闭为 `.12052→.12503`、`.11157→.11401`、`.07348→.07419`。这些只是每个目标风格各一固定来源下的分桶均值，tau 重复不是独立训练来源。

独立复核从最终 `flow.csv` 重算出原报告曾列错的流场分桶。每 tau 混合类别 n=7，`Δt=.01` 在 tau `.2/.5/.8` 的 3000→3500 均值分别为 `.01572→.01337`、`.01647→.01647`、`.02573→.02927`；`Δt=.02` 分别为 `.02066→.01806`、`.02754→.02723`、`.05618→.05819`。正确合同面板的均衡目标风格结果尚未采集，不将旧流场结果转用于该面板。独立核对记录在本地 `.work/internal_function_20261212/review.json`。旧单轨迹、小面板结果不能证明响应预测 BSS 回退或可用于早停。

有效输出包括 [panel](data/internal_function_20261212/functional/panel.json)、[响应CSV](data/internal_function_20261212/functional/responses.csv)、[flow CSV](data/internal_function_20261212/functional/flow.csv)、[summary](data/internal_function_20261212/functional/summary.json) 与 [进度日志](data/internal_function_20261212/functional/progress.jsonl)。首次几次代码修正中，脚本在模型前向前因配置字段名、架构字段映射、缺少math导入和slice统计类型失败；最终版本按checkpoint schema构造 P-Core，严格加载通过，并按状态写出结果文件。

## 证据限制与下一步

online snapshot 仅含生成器参数，不含 optimizer 或判别器状态；P00 两份末端 resume 含 Adam 一阶矩、二阶矩和步数，E01/E06/P05 没有发现相应 resume。因此当前轨迹分析不能恢复实际历史梯度，也不能检查完整 Adam 更新。所有四条轨迹来自 seed42，共用初始化，模块归因仍是描述性单种子结果。P05 的 7 个候选尚未质量评分。

正确合同的 tau=.5 及低/中/高 tau CPU 面板均已完成，见下方配对比较。七个派生候选状态保持 `UNEVALUATED`；功能响应不替代质量评分。

复现参数、训练数据对齐与 K8 二选一合同见 `production_probe.py`；旧 `probe.py` 仅用于核查已完成的合成面板，不应重跑或混入生产合同结果。逐层分析入口为 `src/eval/analysis/internal_stop/layer_dynamics.py`，需要远端 online trajectory snapshot tree；它们没有被复制进独立包。


## 正确 K8 合同面板及同轨迹候选比较

原21行 probe 因凸向量插值和 source/target style 错配而仅作为历史合成诊断保留。修正面板每个目标风格选一个本类 `core_idx_per_style` 样本，并以同一 latent、noise、tau、Q32/Y16 配对两个合法向量：该源图 `u_ex` 与目标类别的固定 K8 子风格 `u_sub`。这正确保留训练的二选一合同，但为机制对照而将两种分支等权，不声称等于生产的75/25抽样总体。

在 `weave_production_probe_20261212_051130` 中，13个状态（P00/P05 各2500/3000/3500，加P05的7个SWA/局部回退/全局插值候选）完成了10个合法条件、tau=.5的CPU面板比较；390条条件响应和130条局部流场记录，墙钟336.0秒、CPU 664.5秒、CUDA未初始化、2线程。独立审计确认13个唯一状态、每状态30响应/10 flow，所有值有限，响应比与delta/full速度范数公式一致。原运行 `summary.json` 把完成数错写为26；独立CSV核验与纠正计数13记录在 `production_probe_candidates/verification.json`，不可引用错误计数。

P05 3500相对3000的十个配对条件均值变化为：null-style `-0.000831`，关闭Q32 `+0.010480`，关闭Y16 `+0.003362`，局部 `Δt=.01` flow `+0.000408`。这些功能响应差值来自单个固定源、两种合法风格向量；P00 也有类似Q32敏感度增长，故这些量没有显示为P05特有的退化预测器。七个候选相对原P05 3000/3500的响应差异很小、方向依量而变；无图像或All750标签，全部仍为 `UNEVALUATED`。13状态全量CSV/摘要见 [候选功能响应](data/internal_function_20261212/production_probe_candidates/responses.csv)、[局部flow](data/internal_function_20261212/production_probe_candidates/flow.csv)、[重算汇总](data/internal_function_20261212/production_probe_candidates/candidate_summary.csv)、[状态与合同验收](data/internal_function_20261212/production_probe_candidates/verification.json)。

另以相同合法K8条件完成P00/P05在2500/3000/3500步的低、中、高tau面板。共6状态、540条响应和180条flow记录，墙钟508.85秒、CPU 992.91秒，CUDA未初始化、2线程；面板3个tau和两个条件分支逐项配对。完整记录含权重、缓存、源码SHA及panel张量，位于 [tau响应CSV](data/internal_function_20261212/production_probe_tau/responses.csv)、[tau flow CSV](data/internal_function_20261212/production_probe_tau/flow.csv)、[panel和源快照](data/internal_function_20261212/production_probe_tau/)。固定面板tau `.2/.5/.8` 的 null-style 响应 P05 3000→3500 为 `.05937→.05819`、`.05236→.05153`、`.05022→.04936`；Q32-off 为 `.19515→.20641`、`.19285→.20333`、`.15818→.16401`；Y16-off 为 `.13170→.13503`、`.12084→.12420`、`.08857→.08901`。P00同期Q32-off也在各tau上升（`.16254→.16103`、`.15394→.15775`、`.13258→.13143`），方向并非完全一致，P05 Q32响应增加因而不能单独解释质量回退。局部flow也随tau及训练臂呈混合变化。这些结论只适用于每风格一条训练来源、两个合法style向量分支的功能面板；响应大小不是目标风格质量、源内容保持或All750的替代量。
