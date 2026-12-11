# E-Core / P-Core 内部早停信号探索

**结论：当前不启用 E-Core 或 P-Core 自动早停。** 在现有可比较的内部信号中，没有一个经训练臂留出、标签成熟时间约束和独立训练重复验证，能证明比固定步数或已知 step/LR 日程更能预测未来质量。E 的 loss plateau 没有在终点前触发；P 的宽松平台规则会在部分运行过早触发，且不能保证质量约束。参数漂移和 EMA 间距随训练阶段变化，但在这 4 条 seed42 轨迹上仍与训练步数/LR 强相关。当前最可靠的判断是保持注册训练长度；P05 loss 平台告警可以作为人工观察提示，不能自动截停。

2026-12-12 补充的 P05 checkpoint 模块动力学、权重候选和条件响应 probe 见[Checkpoint 动力学与功能探针](INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md)。它测量的是训练域模型响应，不是新质量标签或在线预测器；不会改变本报告的“关闭自动早停”结论。

本文的早停预测分析把四条完整中途轨迹与 4090 上有质量结果的单臂 checkpoint 分开处理。事后评分只作质量标签，未作为内部特征。未运行新训练、GPU 推理或 750 任务评测；P05 的少量 CPU 固定条件前向另见 [补充报告](INTERNAL_FUNCTIONAL_CHECKPOINT_STUDY_20261212.md)。

## 数据与统计单位

主 CSV [all_ckpts_metrics_20261211.csv](all_ckpts_metrics_20261211.csv) 为 305 行、25 列，SHA-256 `c81ce98d832706d1b203e3abd4f67d33dd8463392fde1c544266ac42a4a69a25`。字段无缺失、无完全重复；BSS 从记录指标重算的最大差为 `1.66e-6`，All750 内容分和 Top-1 与 `0.8 × Cross600 + 0.2 × Same150` 一致，误差约为 `8e-7`。Top-1 原值为 0–1 比例，定义 `C=All750 DINO-C`、`S=All750 DINO-S`、`T=All750 CSD Top-1` 时，`BSS = -ln((exp(-5C)+exp(-5(S-.411641)/.25)+exp(-5(T-.20)/.80))/3)/5`。

`eval_traj_top4` 是 `eval_tag`，其 48 行覆盖 E01、E06 在 2000/2500/2800 步，P00、P05 在 2000/2500/3000 步；另外将同臂同权重 P 3500 正式终点 8 行并入，得到 56 个轨迹工作点。主轨迹因此只有 **4 个训练臂，E 两臂、P 两臂**。每个轨迹的两个强度和 online/snapshot-EMA 共享模型；它们是工作点，不是独立训练样本。当前确认的独立训练重复数未知。所有四臂来自 seed42 scratch 和各核心共同初始化；没有跨 seed 验证。

CSV 中其余 single-arm 权重也纳入 CPU checkpoint 探针：266 行合并到 68 条唯一 checkpoint 路径，覆盖 20 个训练臂（E 32 个权重文件、P 36 个；30 online、38 posthoc snapshot EMA）。联合评测和 fine sweep 没有被当作新增 checkpoint，因为其路径字段只标出共享 P 权重，而配对的 E 会变；这部分另有 3 个路径字符串，不在本次已验证的单臂权重闭包内。没有把不同 knob、EMA 或同一训练臂不同 step 当作独立实验。

| 数据层 | 范围 | 用途与统计单位 |
|---|---:|---|
| 已评分 CSV | 305 行 | 数据审计和单臂最终/扫描权重身份 |
| 主轨迹评分 | 56 行、4 臂 | 回顾性质量曲线与 regret |
| CPU 权重检查 | 68 文件、20 臂 | 逐文件 SHA、张量结构/有限值、参数范数 |
| 密集权重轨迹 | 4 臂，130 online 快照 | 每 100 步参数漂移；不是 130 次独立训练 |
| 在线训练标量 | 36 个日志点 | E 每臂 8 点，P 每臂 10 点，每 400 步一条 |
| 成熟前瞻标签 | 次一观测间隔 20 点 | E 的间隔为 500/300，P 为 500 步；不是统一 400/800 |

数据审计和逐训练臂覆盖见 [oracle_audit.json](data/internal_stop_20261212/oracle_audit.json)、[轨迹覆盖 CSV](data/internal_stop_20261212/oracle_coverage.csv) 和 [全单臂 checkpoint 探针审计](data/internal_stop_20261212/single_arm_checkpoint_probe_audit.json)。

## 回顾性质量轨迹

All750 BSS 是 DINO-C、DINO-S 与 CSD Top-1 的校准 log-sum-exp 综合量，本文始终同时检查 DINO-C、Same150、Same150 Top-1、Cross120 Ukiyo-e 和 Minimalism，不以 Top-1 单指标挑选。每个工作点相对同训练臂、同权重/强度序列最佳已观测点的 regret 见 [oracle_points.csv](data/internal_stop_20261212/oracle_points.csv)。

E01、E06 的八条 online/snapshot-EMA × strength 序列，精确最大 BSS 均在2800；这是精确最优点的回顾性结果，不排除后文容差与质量guard情景下存在候选节省。曲线也不是所有轴单调：E06 online 在 `l=.75` 的 BSS 从 2000 的 `.478135` 降到 2500 的 `.466922`，再升到 2800 的 `.497352`。E01 online `l=1.00` 的 BSS 在 2500 为 `.593841`、2800 为 `.595136`，但 DINO-C 继续下降。其质量与 Pareto 图见 [E 轨迹图](figures/internal_stop_20261212/oracle_E_quality.png) 和 [质量 Pareto 图](figures/internal_stop_20261212/oracle_quality_pareto.png)。

P 的末段尤能说明多轴和工作点约束的必要性：

- P00 online `s=1` 的 BSS 在 3000 达 `.642558`，3500 降到 `.638533`，regret `.004025`；但 `s=1.25` 的 BSS 仍从 `.622870` 升到 `.629732`。要求两档强度稳健时，不能只根据 `s=1` 提前停。
- P05 online `s=1` / `s=1.25` 的 BSS 都在 3000 达到观测峰值 `.642151` / `.637283`，3500 分别降 `.011494` / `.007492`。因此终点不是所有轨迹的最佳点，但判断 3000 时的在线内部信号仍须可靠预测后续改善/退化。
- P05 `s=1` 的 BSS 虽回落，DINO-C 到 3500 仍略升；Ukiyo-e Top-1 反而从 3000 的 50.0% 降到 3500 的 46.7%。这不是一个“所有质量维度共同饱和”的轨迹。

在宽松的回顾性假设中，BSS 容差 `.005`、再加相对同序列终点的 DINO-C / Same150 / 困难画派 guard，E01 snapshot EMA 在 2500 步可满足，显示 10.7% 训练步空间；P05 online 可在 3000 步满足，显示 14.3%。其余组合通常需要终点。容差放宽到 `.01` 后，P00 online/EMA 的 3000 步点也可进入该情景。**这不是可执行早停结果**：guard 和 regret 都使用了未来终点评分，不能在训练时知晓。所有情景、强度鲁棒约束和 endpoint-guard 对照在 [robust tolerance oracle](data/internal_stop_20261212/oracle_robust_tolerances.csv) 与 [step/regret CSV](data/internal_stop_20261212/oracle_tolerances.csv)。

![E-Core 中途评分轨迹](figures/internal_stop_20261212/oracle_E_quality.png)

![P-Core 中途评分轨迹](figures/internal_stop_20261212/oracle_P_quality.png)

![节省步数与事后质量损失](figures/internal_stop_20261212/oracle_savings_regret.png)

### Online 与 EMA

CSV 的 `posthoc_snapshot_ema` 不是训练期每次 optimizer update 的精确 EMA。四条新训练臂实际记录的是每 100 步 online state，EMA 按右端点做稀疏重构：

```text
m_i = beta^(t_i - t_(i-1)) * m_(i-1) + (1 - beta^(t_i - t_(i-1))) * theta_i
```

E `beta=.994`、P `beta=.996`，源码 `exact_per_update_ema=false`。稀疏 checkpoint EMA 对在线指标的差异方向混杂：E 12 个配对评分点中 4 个 EMA 的 BSS 更高；P 16 个中 7 个更高。它不是稳定的收敛/早停方向指标。主曲线见 [online 与 snapshot EMA 图](figures/internal_stop_20261212/oracle_online_ema.png)，逐点见 [EMA gap CSV](data/internal_stop_20261212/oracle_ema_gaps.csv)。

CPU 权重重构逐张量复算了已存 30 个稀疏 EMA checkpoint，差异最大值为 0，并检验了全部四条轨迹 130 个 online 快照的文件 SHA、step、参数名、形状、dtype 和有限值。[weights audit](data/internal_stop_20261212/weights_audit.json)。扩展单臂调查共38组匹配 online/posthoc EMA 权重配对，其中主四臂占18组、其余16臂占20组，global relative gap 分别为 E `.0052–.0341`、均值 `.0142`；P `.0030–.0476`、均值 `.0159`；cosine 均大于 `.9989`。这些参数差距与路径是训练平滑/步数状态量，未显示跨 seed 预测价值。另有 8 个 CSV 评分别名路径与轨迹 manifest 路径虽然文件 wrapper/hash 不同，但其 generator 参数张量逐个一致，最大绝对差为 0：[alias identity 复核](data/internal_stop_20261212/weights_alias_identity.json)。此核验只涵盖模型权重，不证明 optimizer、RNG 或 E 判别器状态身份。

## 内部信号：能观测到什么

4090 的实际代码根为 `/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code`，分析只读使用该路径下的四个训练臂及 4090 运行日志；GPU 只用 `nvidia-smi` 只读检查，任务开始时 4090 利用率 0%，未执行 GPU kernel、forward、backward、训练或生成。标量、recipe、配置、状态、RNG trace 及实际远端源文件 hash 被快照到 [remote_training_inputs.json](data/internal_stop_20261212/log_inputs/remote_training_inputs.json)，分析命令和 SHA 见 [signals_summary.json](data/internal_stop_20261212/signals_summary.json)。

四条训练均是在线权重训练，没有运行期 EMA 更新。日志每 400 步提供当前该次 optimizer update / 有效 batch 聚合量，不是过去 400 步 moving average：E 记录 `lat/pix/adv/D/gn`；P 记录 `phuber/st/pix/gn`。其语义需按训练代码解释：

- E `lat` 含 Smooth-L1 与 `.20 × Haar(LH+HL+0.5HH)`，Haar 未分开记录。`pix` 已乘 pixel weight，来自第一个 micro 的 RGB/结构 critic subset，不是全 batch 纯 SWD。`adv` 是 ramp 加权但未乘实际 adversarial weight 的 `-D(fake)`；`D` 是 subset hinge loss，不是 discriminator accuracy，也没有 D gradient norm。`gn` 是 G 裁剪前全局 gradient norm。
- P `phuber` 是当前 batch velocity loss，`sqrt(mean(error²)+.05²)-.05`；`st` 是经 clean/mask/tau 条件的 Y16 raw 标量，不含 loss coefficient；`pix` 是 raw SWD loss，梯度在合并时受 `pixel_scale` 约束；`gn` 是合并主损失与加权 SWD 后的裁剪前范数。
- P `rng_trace` 还保存了 SWD 步的 `main_grad_norm`、`pixel_grad_norm` 和 `pixel_scale`。未缩放的 `pixel_grad_norm/main_grad_norm` 可作为机制描述；**乘 `pixel_scale` 后的比率恒约为 0.25，是人为梯度上限，不是学习出的早停阈值**。现有 trace 没有分损失梯度 cosine、timestep 分桶 velocity error 或 D gradient norm。

四臂的完整 online 快照在 step0 和每 100 步保存。相邻参数漂移定义为：

```text
d100(t) = ||theta_t - theta_(t-100)||2 / ||theta_(t-100)||2
dLR(t) = d100(t) / sum(lr_k, k=t-99..t)
```

四条轨迹的 `d100` 从约 `.06–.10` 降至末段约 `.008–.013`。在10个有质量标签的决策时点上，schedule-LR归一漂移为`3.07–3.81`；纳入全部step≥2000稠密状态时为`3.07–4.07`，均有窄幅起伏。10 个有质量时间点上，对“下一已评分点 ΔBSS”的 raw drift Pearson 相关 E `r=.43 (n=4)`、P `r=.88 (n=6)`；LR 归一化漂移相关 E `r=-.48`、P `r=-.79`。这些相关来自两条同 seed 轨迹、时间点互相关，并且下一评分间隔 E 为 300/500、P 为 500 步，**不构成增量预测或显著性证据**。把漂移与 step、EMA gap、梯度比等结合时，按训练臂留一的成熟标签前瞻比较也没有获得足量训练样本或稳定提升。

![内部标量与未来已观测收益](figures/internal_stop_20261212/signals_internal_future.png)

### 因果前瞻比较和真实触发时点

同步成熟前缀分析要求训练标签终点 `end_step ≤ t`；在新训练臂的实时部署中这是必要条件，但会排除已经完成的历史训练臂数据。按第二份研究建议，另做了“其他训练臂已完成”的留整臂回放：对被留出的臂，模型输入仍只使用 `step ≤ t` 的本臂特征；训练目标可使用另一条已完成臂的全部 next-observed 标签。固定 `ridge alpha=1`，每个候选与 step/LR 基线只在相同留出行上比较。E online 的 step MAE `.01258`，`step+grad_norm_cv` 为 `.01211`，表面改善 `.00046`（4个留臂决策）；P online 的 step/LR MAE 为 `.00937/.00932`，`step+main_loss_improvement_400` 为 `.00715`，改善 `.00223/.00217`；P snapshot-EMA 同一候选 `.00655`，step/LR 均为 `.00940`。逐点结果见 [历史留臂预测](data/internal_stop_20261212/signals_predictions_historical.csv) 和 [同一留出行模型比较](data/internal_stop_20261212/signals_model_scores_historical.csv)。这补充了可利用历史数据的探索结果，但每次拟合仅有另一条同 seed42/共同初始化 recipe，E每次2个训练时点、P3个；E收益很小，P收益需要新recipe验证。标签为不等长 next-observed 间隔，不是严格400/800步预测。同步成熟前缀的旧结果仍保留于普通 `signals_*` 文件；两种回放都不能证明跨seed泛化或支持自动停训。

严格的标签可用性是主要限制：精确 400 步没有任何完整对应 checkpoint；精确 800 步只有 E 的 2000→2800 两臂（每条两种权重、强度在臂内聚合）可用。其余未来未知保持缺失，不做插值、也不把未知收益记为零。`next_observed` 标签另列为 E 300/500 步、P 500 步，模型明确是跨不等时距的探索，不等同于 400/800 步未来收益预测。逐点成熟状态和预测输出见 [targets](data/internal_stop_20261212/signals_targets.csv) / [predictions](data/internal_stop_20261212/signals_predictions.csv) / [model scores](data/internal_stop_20261212/signals_model_scores.csv)。

逐日志时点执行的宽松规则情景也没有通过安全门：E 主要在 2800 终点前从未触发；P00 `.02` loss plateau / LR25+loss 场景触发于 3200，但该时点没有 quality label，下一评分点是 3500，因而没有可核实的训练节省。P05 `.02` 单损失平台在 2400 触发，下一个评分点 2500 上的 worst-knob BSS regret 为 `.014535`，Same150/困难类别 guard 未通过；较晚 `LR25+loss` 在 3200 触发，下一个评分点 3500 BSS regret `.011494`。这些阈值是宽松、探索用情景，不是建议上线的 patience/阈值。原始训练触发步、延迟到可评分 checkpoint 的质量回报分别记录在 [signals_rules.csv](data/internal_stop_20261212/signals_rules.csv)。

## 训练 loss 下降与图像质量

当前四轨迹不能用单一结论概括成“loss 下降就是质量提升”或相反。P00/P05 等每 400 步记录的 PHuber 总体下降，但 P00、P05 末段 BSS 有强度依赖的回摆，P05 3000→3500 平均 BSS 下降 `.00949`；同一段不同推理强度各自的差异从 `-.01149` 到 `-.00749`。E 每 400 步 latent loss 波动，而 All750 BSS 大多提升；E06 `l=.75` 质量也先降再升。现有训练 scalar 是单个 batch 即时量，不是稳定滑窗估计；不能据此拟合“连续 N 个窗口平台”并断言图像质量已停。

## 自动早停判决与候选监控

### E-Core

- **最佳内部候选（尚未验证）：** 100-step online 参数相对漂移 `/` 同窗口累计 LR；作为量纲化权重动力学 readout，可辅以现有 `lat` 与 G gradient norm。现有 Haar/GAN/D 量没有足够独立分解或其真实权重/梯度范数，因此当前可在 shadow dashboard 记录上述标量，但不能设停止阈值。
- **本次表现：** 漂移随训练步数下降；有评分的决策点上LR归一化漂移为3.07–3.81；全部step≥2000稠密点为3.07–4.07，next-step 质量关系在 4 个 arm-time 状态中正负都出现。2 个 recipe 同 init/seed，完全不足以交叉验证早停。
- **当前规则与节省：** 以训练日志的真实时点评估，loss plateau 规则在 E01/E06 都未于 2800 前触发。不能称为节省 0%，而是**当前候选未找到安全提前触发点**。

### P-Core

- **最佳内部候选（尚未验证）：** 单位 LR 的 100/1000-step parameter path length；并把 `phuber` 与 Y16/SWD 及 SWD/main 未缩放梯度比分开监控。缩放后梯度比固定 .25，禁止用它作早停信息。
- **本次表现：** 参数 drift 随 step/LR 变化而变；留一臂下一观测收益比较并未证明优于 step-only。严格成熟训练标签下只有少量可比较状态；P00/P05 配方共享 seed42/init，规则训练臂数仍只有 2。
- **当前规则与节省：** P00 `.02` loss 平台/组合情景 3200 才触发，下一可评分终点 3500，没有实测质量下的步数节省；P05 宽松 `.02` 平台过早触发且超出 BSS `.01` 情景容差、质量 guard 失败；安全率未通过。没有可启用规则。

| 机制候选 | 当前可记录项 | 结果 | 判决 |
|---|---|---|---|
| Loss 斜率 | E lat/pix/adv/D，P PHuber/Y16/SWD | 单批即时采样、400步稀疏；不稳定，E/P 目标不同 | 只做日志，不停训 |
| 梯度范数 | E generator gn；P merged gn | 只有裁剪前总范数，没有独立内容/风格梯度 cosine；EMA/critic 范数缺 | 不能证明竞争/饱和 |
| SWD/main 梯度量级 | P RNG trace 中 main norm、pixel norm、cap | 像素分支实际梯度比例受固定 cap=.25 控制 | raw ratio shadow only，cap 不作特征 |
| 相邻参数漂移 | 130 online 快照的 per-layer/full model norm、cosine | 下降并受 cosine LR 驱动；LR 调整后仍随 step、训练配方而定 | 解释性尚可，预测增量不足 |
| EMA-online gap | 38 组匹配文件、四臂 sparse track | 方向/大小依赖步数与实现；训练未维护 per-update EMA | 描述平滑，不作停止条件 |
| gate / 条件响应 | 历史项目的 HF gate、固定 panel 梯度 | R6.1/R6.3 机制与当前 FiLM/SPADE 损失不等价 | 不迁移 `.65` 阈值 |

## 历史证据、成本与可靠性

当前仓库 R6.1 retrospective code [r6_early_stop.py](../../src/eval/analysis/r6_early_stop.py) 说明 2800 是特定稀疏曲线的事后 dual-strength minimax 点，不是 online stopper。更完整的先前纯 CPU 探索报告位于旁边的隔离 checkout `G:\WEAVE_R6.3_4090\docs\system\optimization\training\`：`R6_3_CPU_EARLY_STOP_RESULTS_20261204.md`、`R6_3_CPU_D_REPLAY_20261204.md` 和 `R6_3_CPU_C_GRADIENT_20261204.md`。这些报告对应 E05/P06 的不同 recipe，应只作既有负结果和 probe 成本参考，不并入当前四臂样本。

- E05 51 个 online checkpoint 参数统计耗 6.01 秒 / 631 MiB；raw update 约 `.1135 → .0112`，但 LR-normalized 中后期仍约 3.09–3.24，说明 raw 漂移下降可主要受 cosine LR 混杂。
- P06 CPU B12 480 次固定 probe 回放耗约 1049 秒；既有严格成熟前缀 D 回放只有 16/72 eligible origins，B1/B2 未稳定优于 step+LR；窗口和训练损失语义边界见历史报告。
- CPU C 重算 8 checkpoint × 168,068 个末端参数耗 140.49 秒、峰值 RSS 1.157 GiB；这是每 checkpoint 16.6–18 秒量级的训练域条件梯度 probe，不是可证明净节省的轻量在线监控。
- 本轮四臂权重动力学 44.18 秒、峰值 RSS 约 1.49 GiB；68 单臂终端/稀疏 EMA checkpoint 扫描 36.73 秒、峰值 RSS 约 .91 GiB；8 个 alias state 逐张量核验约 2.55 秒。成本是单次离线 CPU 分析，不等于生产每百步在线探针 p95，不能用来算净收益。

因此最终建议是：**E 和 P 自动早停保持关闭，继续按 recipe 完成既定更新数；可以以只读训练仪表记录 loss 子项、更新范数/LR预算和 P 的未缩放 SWD/main norm，但不得因单指标或 `.65` 旧阈值截停。**

## 最小后续实验

如果要把候选推进成实际早停器，先使用未来新训练 seed，而非回头对本组 CSV 搜阈值：

1. 每个核心至少 4 个独立新 seed/recipe，预注册 400-step 固定跨度标签；在 step 1600 以后每 100 更新保存同一窗口的 loss mean/std、GN、相对参数漂移/LR 积分，以及 P 的 main/SWD 原始范数与 cap。
2. 只用 online 状态作输入；以整训练臂和 seed 为分组的严格成熟前缀，先比较固定 step/LR 基线，再比较最多 2 个内部量。无精确 future label 就留空。
3. 冻结阈值、patience、返回 checkpoint、Same150/困难风格/content guard 和最大质量 regret，再以未参与选参的新 seed 确认；逐项测 probe p95、checkpoint I/O、占卡/阻塞时间和真实训练 wall-time 节省。
4. 只有跨 seed 前瞻增量和净节省同时成立，才考虑 shadow alert；再另行验证授权后的自动停止，不由本次结果直接打开。

## 复现

从仓库根目录运行。四臂权重和日志探针经 SSH 从 `4090` 只读采集并限制为 1–2 个 CPU 线程，不调用 CUDA。代码没有硬编码 SSH alias 或私有路径；目标路径由参数提供，下面出现的路径是本次复现实例。主 CSV oracle 和日志信号分析在本机纯 CPU 运行。

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
python -m src.eval.analysis.internal_stop.oracle `
  --csv docs/performance/all_ckpts_metrics_20261211.csv `
  --output docs/performance/data/internal_stop_20261212 `
  --figures docs/performance/figures/internal_stop_20261212

python -m src.eval.analysis.internal_stop.weights `
  --runs-root /root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code/runs/tuning_24h_seed42 `
  --arms E01_pixel8_attempt4 E06_adv075_frozen P00_b64_frozen P05_pool25_frozen `
  --output docs/performance/data/internal_stop_20261212

python -m src.eval.analysis.internal_stop.single_arm_probe `
  --metrics docs/performance/all_ckpts_metrics_20261211.csv `
  --code-root /root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code `
  --output docs/performance/data/internal_stop_20261212

python -m src.eval.analysis.internal_stop.alias_identity `
  --runs-root "$root/runs/tuning_24h_seed42" `
  --output docs/performance/data/internal_stop_20261212/weights_alias_identity.json

python -m src.eval.analysis.internal_stop.signals `
  --inputs docs/performance/data/internal_stop_20261212/log_inputs/remote_training_inputs.json `
  --points docs/performance/data/internal_stop_20261212/oracle_points.csv `
  --future-windows docs/performance/data/internal_stop_20261212/oracle_future_windows.csv `
  --weights docs/performance/data/internal_stop_20261212/weights_dynamics.csv `
  --output docs/performance/data/internal_stop_20261212 `
  --figures docs/performance/figures/internal_stop_20261212

python -m pytest tests/analysis/internal_stop/test_signals.py -q
```

上面的远端参数仅用于说明本次分析用到的路径。实际脚本参数化的是 `--runs-root` 和 `--code-root`，应先把权重/源码树只读镜像到本地（或在远端相同工作树上执行）并填入对应路径；本次已完成的 68 文件探针具体命令记录在 [single_arm_checkpoint_probe_command.txt](data/internal_stop_20261212/single_arm_checkpoint_probe_command.txt)。`alias_identity` 的源文件 SHA 为 `077752bb9c962fa4ea2596b8aa0ecf67457919dae284fdba963a8ff8f491012a`，脚本可参数化复跑。训练代码身份、每个源文件 SHA、CSV、日志、recipe、config、status 和 RNG 快照均记在 data 目录；分析不会自动启动任何远端任务。完整命令和产物索引另见 [数据目录 README](data/internal_stop_20261212/README.md)。

主要机读结果：[CSV审计](data/internal_stop_20261212/oracle_audit.json)、[轨迹点](data/internal_stop_20261212/oracle_points.csv)、[未来窗口](data/internal_stop_20261212/oracle_future_windows.csv)、[内部标量](data/internal_stop_20261212/signals_scalars.csv)、[预测](data/internal_stop_20261212/signals_predictions.csv)、[规则回放](data/internal_stop_20261212/signals_rules.csv)、[全部单臂权重范数](data/internal_stop_20261212/single_arm_checkpoint_probe.csv)、[逐层权重动力学](data/internal_stop_20261212/weights_layers.csv)、[EMA配对](data/internal_stop_20261212/single_arm_ema_pairs.csv)。
