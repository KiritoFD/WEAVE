# CLEAVE Final：论文采纳模型的训练配方与专家交接报告

**核查日期：2026-11-29。对象：论文 `icme2027/paper.tex` 当前采纳的闭集 CLEAVE Final。**

本报告围绕 E-Core、P-Core 及其必需的 Conditioning、A3、S10B，汇总实际代码、训练超参数、历史决策证据、复现限制和下一轮调参建议。开放参考 CLEAVE-One 仅作为独立研究边界说明，不冒充当前闭集模型。新训练、性能复测和权重更新均不属于本次交接工作。

## 1. 已锁定的模型身份

| 部件 | 论文采用配置 | 权重/来源 |
|---|---|---|
| E-Core | `UnifiedHybridUNet`，11,131,268 参数，Zero-DINO，2800-step EMA | `runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` |
| P-Core | `PCoreSLFUNet`，44,540,532 参数，base_dim=208、cond_dim=384、u_dim=417，3500-step EMA | `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` |
| Conditioning | 冻结 ConvNeXt-Tiny Stage-3、Stiefel Q32、K8/417-D 场景路由风格库 | V32 训练侧拟合资产 |
| A3 | 低频亮度与色度解析匹配，alpha_y=alpha_c=1 | V34 训练侧统计，无学习参数 |
| Decoder | S10B / 旧 S10，同一组权重，10,657,943 参数（含 PQC） | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` |
| P 推理 | ws_mul=1、wc_mul=1.2、dtau0=-.05、6名义步 | V35 P6 锁定配置 |

高内容请求可以在 E 后直接经 S10 输出；重绘路径为 E→A3→P→S10。E/P 独立训练。闭集六名义步积分器的首步包含 midpoint：7次四分支 P 调用，即28次单条件等价 P 评估，加1次 E，共29次。

![All750：同一750任务输出的内容、风格与效率总览](../performance/protocol_comparison/figures/all750_triptych.svg)

首页只保留 **All750** 总览。图复用现有产物；`All750=.8×Cross600+.2×Same150` 是同输出聚合，分母不足的外部方法保留实际有效任务数。正文保留Cross600和Same150明文数据用于决策，不重复并排放两张相近图。论文当前第一页也已采用这一All750图。图中速度为各方法已归档计时，具体硬件/batch/缓存边界见原图说明。

## 2. 阅读顺序与证据优先级

报告将训练配方、决策证据、系统推理和调参分章；每章均把“实际执行”“代码默认值”“建议候选”分开。运行产物/权重与同版本执行代码优先于历史总结；旧文档的“源码缺失”“冷启动”“25 NFE”等表述不能覆盖当前核查事实。

当前本地已发现 V29/V32 的核心源码，但部分训练池缓存缺失；源码存在不等于原始训练资产齐全。论文与历史表中的口径差异、Same150、All750 和 Cross600 的关系在证据章节单列。

## 3. 专家应先关注的结论

- 保留双核分工：E 学一致的跨画派单步编辑；P独立学习真实画作的条件流，在推理时重绘E/A3草稿。
- 保留选择性信息过滤：Q32 约束二阶通道相关；不能声称消除了全部空间风格信息。
- 保留当前3500-step P EMA。P5 的失败续训重建了优化器状态，不证明所有更长训练都无效。
- 先解决原始数据/缓存与完整 resume 的交接，再做训练改动；不要把更低训练 loss 当成前沿改善。
- 闭集训练曾借助 test750 选型，不能再把该集合当成从未接触的最终泛化测试集。

### 当前训练参数速查

| 项 | E-Core现役 | P-Core C2现役 | S10最终恢复链 |
|---|---|---|---|
| 实际updates | 2800 | 3500 | 1000→600→1400→400，各阶段预算/早停不同 |
| 初始化/监督 | 从头student；V22两端点连续编辑+same恒等 | 从头Noise-to-Data FM；真实latent终点 | A0 Taylor剪枝继承，真实图重建 |
| AdamW peak LR | G4.5e-4；D2e-4 | 3e-4 | 1e-4→2e-5→3e-5→1e-5 |
| betas / weight decay | G/D(.5,.99)；1.5e-4/1e-4 | (.9,.99)；1e-4 | (.9,.99)；1e-4 |
| warmup / LR地板 | 150 / 8%peak | 200 / 2e-5 | 每阶段20 / 10%peak |
| batch / pixel子样本 | 96，micro32×3；每步pixel4 | 128=109self+19PoolC；隔步high-t最多6 | 目标64，实际取决micro×accum；LPIPS512 |
| EMA / 最终权重 | β=.994；EMA | β=.996；EMA | β=.999维护，但选online best导出 |
| 梯度clip | G1.5 / D2 | 1；pixel梯度目标主梯度.25，放大上限2 | 1 |
| 主损失 | λ加权Huberβ.06+.2Haar；+.38pixel；GAN最高.05 | PHuberδ.05+.10masked Y16；高t endpoint SWD | L1+.5LPIPS AlexNet；首恢复段纯L1 |
| 未联合训练部件 | A0/CNX/S10冻结；A3不套E-only | A0/CNX/S10冻结；C2未训A3 bridge | A0 encoder冻结；PQC随decoder训练 |

这张表不能代替完整章节：P的实际micro未写入C2manifest，masked Yloss会随micro分组改变；S10脚本的目标64不保证实际64。所有Loss子项、精度与随机流见01–03。

### 收束后的下一轮建议

1. 补齐原训练池/manifest并保存完整resume，冻结当前权重hash与独立train-only校准集。
2. 先只比较P的原`first6`与一个`random6`高t像素监督候选。每臂500–1000updates用于坏趋势筛除；源码已确认取样偏向batch前部，收益尚未实测。
3. 有趋势才完成3500updates、加第二共同seed及完整test750/独立holdout；按多强度Pareto、Same150、错目标和source-cluster CI决定采用。
4. 此后再分别研究PoolC10/15/20%局部配比、完整优化轨迹的训练时长、E教师血缘；不默认开启多因素大网格。

详细预算、候选阈值、判负依据和未探索项见[04专家建议](04_EVIDENCE_AND_TUNING.md)。现役A0为艺术数据微调Encoder；S10的20参数差是PQC；s=.60最终τ₀=.845，s=1.50最终τ₀=.31；这些复现关键点已按源码纠正。

**交给专家时：** 先读本页，再按01/02核对两核配方，03核对输入/资产/Decoder，04查选型证据。04第10节提供可直接发送的评审问题和回函表，请专家给出最多三个有优先级的单因素候选、精确参数与代码位置、两阶段预算、采用/停止门，并说明哪些已有负路线不建议重开。19个当前主工作点及原始来源也已在04明文列全。

## 4. 报告章节

- [E-Core 训练与监督血缘](01_E_CORE.md)
- [P-Core 训练、Conditioning 与 P 端目标](02_P_CORE.md)
- [双核系统、A3、Decoder 与完整推理契约](03_SYSTEM_AND_REPRODUCTION.md)
- [历史证据、探索边界与专家调参建议](04_EVIDENCE_AND_TUNING.md)

## 5. 原始入口

- [论文源文件](../../../icme2027/paper.tex)
- [当前系统说明](../README.md)
- [E-Core](../../e-core/README.md) / [P-Core](../../p-core/README.md) / [Conditioning](../../conditioning/README.md) / [Decoder](../../decoder/README.md)
- [V35 评测与锁定入口](../../../exp/v35_final)
- [V34 P-Core 训练入口](../../../exp/v34_frontier/train_common.py)
- [V32 E-Core 训练入口](../../../exp/v32_nodino/train_ecore_nodino.py)

> 对应章节分别标出代码核查和实际运行记录；建议超参数不应被读作已获实测收益。该报告刻意保留尚未解决的来源血缘、外部效度与训练恢复问题，供专家据此制定后续研究方案。

## 6. 本次交接核验范围

- 本地E/P/A0/S10/K8/A3六个文件的bytes和SHA256已核对；11个关键源码文件的工作树SHA256已记录在03，便于另行移交被gitignore的源码快照。
- 15行推理schedule用源码函数CPU求值核对；现役19点质量表与既有聚合JSON逐值核对。没有运行新的训练或GPU质量评测。
- 五份文档的相对链接（含图）、代码围栏、Markdown表格和每文件1500行上限已检查；现有7页论文PDF第一页经渲染确认仅有All750三联图。
- 仓库Markdown链接护栏通过。绝对路径护栏发现已有 `exp/paper_evidence/score_sg_instances.py:23`、`storage_3060.py:12,72` 违规；这些文件不属于本次文档改动，报告不把该检查记作全仓通过。
- 原训练池、原run未存的micro/环境/optimizer等缺口仍按03列示；本次完成的是可供专家评审的报告，完整从原始数据复训仍须补齐资产。
