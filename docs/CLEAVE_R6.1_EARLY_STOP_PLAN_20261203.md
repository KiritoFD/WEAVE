# CLEAVE R6.1 早停证据与 CPU 验证计划

截至 2026 年 12 月 3 日，本地可复算材料包括 R6.1 的 25 个 P111 checkpoint / 50 个 full750 强度点、一个 15-task CPU probe 摘要，以及历史 oriented-HF gate 的 CPU JSONL。**没有可用的 R6.1 `.pt` checkpoint、CPU probe 原始逐点 JSON 或训练 loss / 梯度时序**，因此本阶段只做摘要级 CPU 复算与状态机重放；没有加载或推理 R6.1 模型，也没有 GPU 运行。结论是：历史确实实现过内部早停，但它在特定 LL/HF 路由架构上做过跨 seed / probe-batch 的事后选点验证；它不是已经验证的 R6.1 早停器。

## 一、R6.1 checkpoint 曲线的事后界限

50 个点来自**同一 seed、同一 P111 训练轨迹**的两档推理强度，不是 50 个独立训练重复。25/35 个密集步数已完成，已测公共步数为 100–2100（每百步）、2400、2800、3200、3500；缺 2200、2300、2500–2700、2900–3100、3300–3400 十档。step 2200 没有完整 eval。曲线进程已退出，不在运行。

| 回顾选择的步数 | 已测 s=.85 最优 Q regret | 已测 s=1.00 最优 Q regret | 相对 3500 更新数节省 |
|---:|---:|---:|---:|
| 2400 | 0.008559 | 0.033394 | 31.4% |
| **2800** | **0** | **0.003843** | **20.0%** |
| 3200 | 0.006521 | 0 | 8.6% |
| 3500 | 0.011158 | 0.000574 | 0% |

2800 是当前**已观测子集**上两强度最大 regret 最小的共同步数；等权平均的两强度 Q 在已测点上也于 2800 最高。这个 *retrospective oracle* 看到了未来评测才选出 2800，缺失步数还可能含新的峰值。它可支持下一轮比较**固定 2800 步周期与固定 3500 步周期**，但不能称为 online stop，也不给完整轨迹 regret 保证。s=.85 的最大 Q 在 2800，s=1.00 在 3200；两档 Top-1 已测最高点为 1900，但比 2000 步只多 2/600 和 1/600 个任务，未作逐任务差异检验。

步数反应率也不是一个通用峰：从 2800 到 3200，s=.85 的 DINO-C 仅 +0.000090、DINO-S −0.002344，Q 降 0.006521；s=1.00 的 DINO-C +0.000597、DINO-S −0.002087，Q 仍升 0.003843。负对数综合分强调内容与风格中相对较弱的一侧，故不同推理强度的 Q 峰可错开。选择停止目标之前，必须固定服务侧强度集合、指标聚合与返回哪个 checkpoint。

可复算输出由 CPU 脚本 [r6_early_stop.py](../src/eval/analysis/r6_early_stop.py) 产生：[CPU 分析 JSON](performance/data/r6_1_early_stop_analysis_20261203.json)。脚本读取固定快照和历史 gate trace，不导入 Torch、不加载模型，也不把缺失未来假定为无增益。

## 二、CPU probe 与 step/LR 的可识别性

已有 CPU 面板每档耗时 1124–1168 秒，约 19 分钟。以实测 microbatch 256 的 P111 训练吞吐折算，少训 700 更新约节省 466 秒 GPU 训练时间；旧评测式 CPU probe 比这段训练时间更长。CPU 资源可与 GPU 并行，但并非免费，停止器要计算探针成本后的**净 wall time**，不只报省下的 GPU updates。

面板是 15 个任务（12 Cross、3 Same），目标全部为 Early Renaissance，分数按 Cross 的 C/S 均值后再套负对数公式计算。其名义 `draft_lambda=.75` 未用于 E 草稿；实际草稿为 .50、tau0 .79、内容引导 3.0，正式 full750 s=.85 曲线是草稿 .75、tau0 .74、内容引导 3.6。前四个 CPU checkpoint 的权重 SHA 和 full750 manifest 一致；step 2800 的 CPU 记录没有 weight SHA。CPU 面板 1200→2000 的 Q 降 0.01050，而正式 full750 增 0.16346；协议多处不同，不能把这组差值解释成同 schedule 预测的受控失败。

CPU probe 中，interaction RMS 在 400/800/1200/2000/2800 严格随 step 上升；正式 full750 Cross600 Q 在同五个步数也严格递增，Spearman 都为 1。**它们在这五点上与 step 提供同一排序，因此没有证据证明 RMS 在已知 step 后增加预测价值。** 但单调性也不证明任何幅值、差分或归一化变化率在别的 seed / 轨迹上都无效。

执行分析时必须把同 seed 全部 checkpoints 放在同一份评估折。相邻点高度相关，随机把 checkpoint 拆入 train/test 会泄漏训练阶段。由于当前样本只有一条 R6.1 seed 轨迹，只能做顺序前缀预测；缺失后段视为 censored，不能当“后续无收益”。历史统一早停器要按 seed 留一验证，而 batch2/4/8 同 seed 扰动仍是一条训练轨迹，不可计作三个独立 seed。

## 三、历史内部 gate：做过什么，证据到哪一步

仓库中真实实现过的 `InternalDynamicsState` 并非“只看 gate”。其门槛要求 epoch ≥ 3、gate_mean 增量大于 0，且共享骨干 LL/HF loss 梯度范数比的相邻读数比 `rho_t/rho_(t-1) ≤ 0.65`；旧 gate 模型有专用 LH/HL 高频路由、HF head，并分开计算 LL 与 HF loss。聚合结果记录 seed42→epoch4、seed7→epoch4、seed123→epoch3，seed42 probe-batch2 和 relative batch8→epoch4。CPU 重放现存 JSONL 时，seed42 与 seed123 trace 有 `stop_requested`，batch2 与 relative batch8 也有对应记录；seed7 的 15 epoch trace 和绝对 batch8 trace**没有**停止请求。后两者的 epoch4 选择是对完整训练 trace 的事后回放/重选，不是线上真正停训，更不表示节省了训练时间。

这些结果证明特定旧架构的状态机行为可以复现并对一些初始化 / probe batch 变化有描述性稳定性；并未证明 `0.65` 可迁移到任何模型。R6 P-Core 用 Pseudo-Huber velocity + Y16 为主损失，没有独立 LH/HL 路由和 loss-head 分解，不能直接复用旧统计量。当前 R6 训练循环能短暂算出 PHuber / Y16 / pixel / global grad norm，但日志只在非 R6 分支记录；归档的 EMA 权重不足以逆推出 optimizer 梯度、更新向量或 loss 走向。本地没有实际 R6.1 权重，也缺训练数据上的 probe batch，所以现阶段无法 CPU 重放 R6.1 模型内部信号。

## 四、需验证的候选与上线门槛

候选只保留两个，避免在单条曲线上搜大量指标：

1. **B1，训练目标分组梯度信号。** 在固定 CPU 训练 probe 上分开求 Pseudo-Huber velocity 与 Y16 对同一共享层的梯度向量；记录 norm ratio 及两者 cosine。这里 cosine 的符号比 norm 单独更贴近“目标梯度彼此相助还是相冲”，但依旧不是验证集质量方向。比较相邻窗口及其相对 step/LR 基线的增量预测力。
2. **B2，固定输入的有符号条件响应。** 对相同 latent、noise、timestep 计算 CFG 的 style / content / interaction signed velocity 差、方向余弦及相邻 checkpoint 的漂移。SPADE 的 `gc/bc`、FiLM 的 `gs/bs` 调制残差可作为描述性 feature；参数尺度依赖明显，不能单独解释为“有效风格 gate”。Gamma 同时改变空间输入与 embedding，不是隔离调制开关。

先取得固定训练 probe batch 和可校验的原始 R6.1 checkpoint，再 CPU 计时：hook / gradient 采样不能占掉所省训练时间。使用训练 trace 作为 feature，仅用之后 400 / 800 次**前瞻**更新的 full750 Q 增益作标签；Q 必须固定按 C/S 均值计算。先报告 step/LR baseline，再报告 B1/B2 是否在留出**训练 seed**上降低 Q gain 预测误差和净 regret；Holdout 只用于最后一次固定策略验证，不用于阈值搜索。

上线还需：预先约定部署强度分布、stop checkpoint 选择、质量容差和 probe 计算价格；评估净 wall-clock、训练资源、质量 regret、超容差比例及 seed 间置信区间；与同成本 step/LR 策略正面对比。未证明独立 seed 上同等质量风险下净省时之前，**保留记录器，关闭自动停止**。当前不启动 GPU，也不要求提前续跑密集曲线。
