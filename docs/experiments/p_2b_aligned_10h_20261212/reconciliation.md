# P-Core 2B 条件对齐 10 小时计划对账

日期：2026-12-12。本文是本地证据与协议的只读审计，没有使用 GPU，也没有验证 4090 当前进程状态。它记录计划成立所需的合同、已知边界和减臂规则，不把计划目标写成实验结果。

## 结论

10 小时实验的研究问题成立：让 P-Core 训练条件更接近已验证的 K1 + No-Struct 2B 推理条件。训练计划的 3500 updates、SWD 开启、配对 RNG、β=.996 posthoc EMA 与 P00 配方方向一致；但新训练臂不能只靠 JSON 配置启动，因为当前 P-Core wrapper 和采样逻辑仍固定 K8/A0、75% 实例统计 +25% K8 子原型及 `drop_content=.30`。在启动任何正式新臂前，必须把两个新变量写入配置及 recipe/request 哈希，确认三臂从同一份可核验的 step-0 张量开始，并先冻结搜索集与参考图像合同。

本地进度记录称 4090 的 100 步 smoke profile 耗时约 0.8 分钟、峰值 19.291 GiB，预热期间约 347 W；这是有用的吞吐/占用实测，不等于三个正式训练臂已完成，也不能代替完整执行路径的预算复核。计划 10 小时合计 600 分钟，其中 profile/搜索 105 分钟、训练最多 240 分钟、训练后评测及归档 255 分钟。若三臂成本超出训练预算，保持完整验证时间，按 P11、P12、P13 的顺序开跑，先跳过尚未启动的 P13，再视剩余预算跳过 P12；不得把未完成步数的臂当作完整训练臂。

## P00 训练基线合同

本地留存的远端 P00 训练输入快照位于 `docs/performance/data/internal_stop_20261212/log_inputs/remote_training_inputs.json`。其中 recipe SHA-256 为 `0fd9d5c7b1af061bff8c2d299d44bf395d39443e7bd3eb36a116911b0b1e6475`，配置 SHA-256 为 `9627153ff846e7d20964167562e7582c61a3addae1122df37b9941e3edb3dcd8`。快照记载 seed 42、shared-random step-0 初始化声明、paired RNG、3500 updates、effective batch 64、microbatch 32、LR `3e-4`、warmup 200、最低 LR `2e-5`、Pool C `.15`、SWD 开启、在线权重及每 100 步轨迹。

P00 使用 `online_only=true`、`ema_weights=[]`、`posthoc_beta=.996`。因此 β=.996 表示从在线轨迹另行派生的 posthoc EMA，不表示训练过程中维护了逐更新 EMA 权重。新臂须保留在线 checkpoint/轨迹，并把 posthoc EMA 作为独立派生物记录来源步数、β、输入在线权重身份和输出 SHA；不得把两种 EMA 实现混称为同一个训练权重。

P00 的解析配置与远端日志明确记录 `analytic=A0`，因此训练没有启用 A3 bridge。计划三臂都应保持 A0，使 `drop_content` 改动不同时改变 A3 bridge 暴露量。P00 训练采样是二选一而非向量插值：75% 来自实例风格统计，25% 来自目标类别 K8 子原型；`drop_content=.30`、`drop_style=.15`，未 drop 时 `layout_scale` 在 `.25–1.0` 采样。K1 的唯一对齐定义是每个目标类的 8 个预编译子原型不加权算术平均 `sub_raw417[tid].mean(1)`，与当前推理一致，不是对所有训练实例重算的均值。

本地 `runs/bundle_P00` 的 P00、E00、K8 bank 和 A3 priors 文件 payload 与当前 frontier 登记的大小/SHA 相符；但同目录 `manifest.json` 仍列旧 P-Core/P8 与旧 E-Core 来源、哈希及大小，是陈旧元数据。当前 P00/E00 payload SHA 分别为 `cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16` 和 `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35`；K8 bank SHA 为 `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a`。本地 bundle 可用作已训练权重的对照身份，但本地训练目录和 `P_step0.pt` 不存在，历史记录的 `shared_init_provenance` 为空。故“paired RNG”与 recipe 中的初始化声明还不足以证明本轮三个新臂使用了相同初始张量。正式启动前必须取得/重建同一 step-0 文件、验证 SHA，并在每臂 manifest 中登记该 SHA；不要从已训练 P00 权重反推初始身份。

## 训练实现合同与独立 CPU 审核

源码核对位置：`src/train/core/recipes/p_core.py` 负责 P-Core wrapper 和 recipe allowlist；`src/train/core/p_core.py` 固定训练模式及采样逻辑；`src/train/config.py` 校验在线/EMA 配置；配对随机数派生位于 `src/train/core/support/paired_p_sampling.py`。目前 wrapper 固定 `style_mode="k8"`、`analytic_mode="A0"`，训练采样仍硬编码 75/25 与 `drop_content=.30`。因此要实现本计划，必须在活跃 `src/` 路径中增加受控的 style-source 比例、K1 原型开关/来源及 content-drop 配置，并让解析后的值进入 canonical request SHA、recipe 和 trajectory contract hash。只修改 JSON 而不修改 schema/wrapper/采样路径，会产生“记录了参数、训练却没采用”的假实验。

应保持共同条件：44.54M 架构、A0、SWD 开启、seed/step-0 初始化、paired RNG 派生流、batch/LR/warmup、Pool C、优化器及 3500 步日程。三臂具体合同为：

| 臂 | `drop_content` | 风格来源 | 因果问题 |
|---|---:|---|---|
| P11 | .65 | 75% 实例 +25% K8 | 提高无内容条件训练比例 |
| P12 | .30 | 50% 实例 +50% K1 | 训练风格统计是否适配 K1 推理 |
| P13 | .65 | 50% 实例 +50% K1 | 两因素是否有交互 |

paired RNG 需要让不同臂在共同随机维度上可配对，同时新增 Bernoulli 概率、原型来源和任何新采样流都要进入合同及日志。单独验证 RNG seed 相同不够，需确认每步派生流/样本索引协议相同。P00 本身保持不动作为历史对照，不能用修改后的采样规则重跑后仍称其为原 P00。

时间成本只能由同一执行路径上的实测 profile 估算。代码每步运行时记录实际秒/更新；过去其他 batch 或 SWD 设置的 4090 速度不能外推。profile 应采用正式臂的 batch、microbatch、SWD、精度、数据缓存、编译及轨迹写盘设置，并单独报告预热步与稳态吞吐、显存峰值和 GPU 利用率。若 100 步 smoke 和正式路径不一致，smoke 数只作为近似，不作为三臂准入依据。

## 推理基线、计划历史与早停边界

当前 `docs/performance/data/paper_frontier_20261212.json` 给出的 P00 K1 + No-Struct 2B、`s=.90` All750 结果为 BSS `.659643`、DINO-C `.599559`、DINO-S `.578709`、CSD Top-1 `78.67%`。在匹配内容 `C≈.63036` 的插值处，Top-1 约 `76.43–76.51%`、DINO-S 约 `.5674–.5676`。这些是本轮挑战门槛的当前参照，不是目标保证值。当前曲线文件的 Top-1 用 0–1 比例，frontier/holdout 摘要用百分数；合并计算 BSS 或差值前要统一单位。

`WEAVE_4090_NEXT24H_FINAL_REPORT_20261211.md` 中的旧数值（例如 E00×P00、BSS `.6457`、`C≈.6304` Top-1 `73.30%`）来自旧推理条件/调度扫描，不能直接当作当前 K1+No-Struct 2B 基线。应以相同 E00/P00 权重、K1 bank、No-Struct 2B 路径及冻结后的单一 λ/τ/`w_eff` 配方重算对照，并保留已有 0.8/0.9/1.0/1.25 强度点，不要把推理配方变化记成训练臂收益。

旧报告曾写固定 `s=1.00` 质量单调上升至 3500；后续 `EARLY_STOP_INTERNAL_SIGNALS_20261212.md` 的逐强度记录显示 P00 在 3000→3500 步、`s=1.00` BSS `.642558→.638533`（下降 `.004025`），而 `s=1.25` `.622870→.629732`（上升 `.006862`）。P05 两个记录强度都下降。故 3500 是注册训练长度，不是已证明的普适最佳 checkpoint；本轮按固定长度完成，不启用自动早停，也不把单一强度的末段曲线推广为全强度结论。终点评估应覆盖相同的强度档位并报告逐强度结果。

## 搜索集、F1 Holdout 与参考 RGB 身份

计划中的 150–200 源图 λ/τ/2B 搜索面板尚未找到已冻结的独立协议。现有 `train_calib_300` 是 60 个训练源图、300 个任务，且本地 spec 缺失；Test750 有 150 个源图并被过往报告反复使用；V18 Holdout 是 300 张作品拆成 150 个 source 与 150 个 reference，形成 Cross600+Same150，曾用于既有验证。它们都不能无条件充当全新搜索集。搜索前应冻结一个分层的 source/ref/task 清单及哈希，且与最终 F1 artist holdout 完全隔离。

F1 artist holdout 是更严格的 150 位未见作者、750 个全 cross 任务；它与允许 Same150 的 V18 作品留出不是同一协议。当前 F1 spec/audit 不在本地，仓库旧 `runs/paper_audit/audit_4090_status.json` 记载 F1 stage return code 1，因此不能称其已通过或用旧记录代替本轮结果。若 10 小时内无法重建并验证 F1 spec/raw 与模型身份，应把 F1 标记为未验收；已参与搜索的 All750 结果不能包装成独立泛化证据。

当前进度文档记录 All750 的 reference RGB 清单有 121/150 个文件哈希漂移，而裁判 reference feature cache 跨机字节哈希一致。使用固定 referee cache 可以支持按该缓存合同评分，但不证明原始 RGB 文件身份完全复现；报告应分开记录原图 SHA 状态和 feature cache SHA。另，本地 V18 `src/eval/holdout.py` 曾把 uint8 `raw_rgb` 直接传入 `FeatureStack.lpips_vs`，其 reference 输入合同要求 `[0,1]`；F1 evaluator 已显式除以 255。故现有 `holdout_new_20261212.json` 中约 `.8` 的 LPIPS 应标为未验收，先修正/确认输入范围并复算；不要据该 LPIPS 作模型排序。该问题不自动证明其他裁判指标也错，但它们仍需各自按冻结的 RGB/cache 预处理合同核验。

## 10 小时执行与减臂规则

1. **先冻结资产和协议。** 冻结 E00、P00、K1 bank、A3 priors、裁判/任务列表、search panel、参考图与特征缓存 SHA；核验 step-0 初始权重 SHA、代码 revision、配置 SHA 和 4090 实际运行树。权重 bundle manifest 陈旧项须单独注明，不能引用旧来源字段。
2. **profile 与搜索最多 105 分钟。** 对 λ×τ₀ 九点及完整 2B `w_eff` 曲线搜索只选一个共同配方，固定同一配方给 P00 与全部新臂；搜索日志必须保留逐求解步权重和最终 τ。不得在 F1 上选参。
3. **训练最多 240 分钟，串行执行。** 若完整 profile 预估 P11 不能在剩余训练预算内完成 3500 步并留出采样/归档余量，不启动不完整臂。完整 P11 后才考虑 P12，然后 P13；预估超时先舍弃尚未开始的 P13，再舍弃 P12。不得中途缩短已登记臂来制造“完成”，也不得同时开多个训练进程。
4. **每臂后立即固化证据。** 保存配置、recipe/request SHA、step-0 SHA、日志、在线权重/100 步轨迹和 posthoc EMA 衍生清单；本地文档记录实测秒/更新、ETA、峰值显存/功率与进程状态。评测用同一个 λ/τ/引导配方和固定的 `s∈{.80,.90,1.00,1.25}`，并报告 K1+2B 全点与少量 K1+4B 深端参照。
5. **评测预算保持完整。** 60 分钟快速筛选、105 分钟入围 All750、70 分钟 holdout/对照及 20 分钟报告归档不可被训练搜索挤占。只让至多两个候选进入完整 All750；固定内容水平比较 Top-1、DINO-S 和 LPIPS，同时报告 Same150 与逐画派结果。缺 P12 时不得声称已隔离 K1 主效应；缺 P13 时不得声称测得交互效应。

## 验收措辞

在本地源码合同、step-0 身份、search panel、reference RGB/cache、评测 runner 与本轮远端日志全部闭合前，结论只能是“计划准入条件/阶段性探测”，不能声称三个训练臂完成、训练数据真正配对、F1 泛化通过或 holdout LPIPS 胜出。若只有 P11 完整，应把结果写成单因素探索；若 P11+P12 完整而 P13 被删，可讨论两个主效应的有限证据，但不得估计交互；若只跑部分 All750，标记为筛选集结果，不称作最终质量验收。

主要本地证据：`docs/performance/data/internal_stop_20261212/log_inputs/remote_training_inputs.json`、`docs/performance/data/paper_frontier_20261212.json`、`docs/performance/data/holdout_new_20261212.json`、`docs/performance/EARLY_STOP_INTERNAL_SIGNALS_20261212.md`、`docs/experiments/p_2b_aligned_10h_20261212/progress.md`、`src/train/core/recipes/p_core.py`、`src/train/core/p_core.py`、`src/train/config.py`、`src/eval/holdout.py`、`exp/paper_audit/f1_artist_holdout.py`。
