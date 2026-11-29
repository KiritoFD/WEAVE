# 01｜CLEAVE 项目进展与科学证据总账

**审查状态：R3 证据总账 / 2026-11-29 执行后更新。** 保留 R2 既有实测证据，并加入 3060 S1/S2/S3 的当前逐任务验证。历史计划不构成完成产物。新增结果来自 3060 WSL 同步的原始行、摘要、合同和 hash；A2/A3 统计在本地从保存的逐任务行重算，没有启动模型推理。各协议读数不能任意拼接。

## 1. 项目当前处于什么阶段

WEAVE 最早探索低维 latent 的一步编辑和短程生成，随后以 PRISM/CLEAVE 为主线研究内容条件泄漏、源风格锁定以及轻量解码。现役 CLEAVE 已经不再是一个单一流模型：它是高保真一步编辑 E-Core 与多步重绘 P-Core 的专门化组合。V35 完成闭集模型定型及大量受控归因；V36 建立开放域生成底座；V37 验证两种 Reference E 续训方案但均未升级；3060 工程优化获得已验收的实质速度收益。论文仍主要采用 V32 的叙事与数字。

| 阶段 | 做了什么 | 到目前为止的结论 |
|---|---|---|
| 历史 WEAVE / PRISM | 直接算子、流匹配、不同容量和条件约束 | 强重绘与高保真不是同一优化目标；不能直接以历史较小模型替代最终模型 |
| V28–V32 | 一步编辑 E，生成 P，紧凑 S10 解码，ConvNeXt/Q32 | E 的独立价值、生成端无 DINO 条件、结构保留机制成立；历史参数与速度已被后续版本更新 |
| V34–V35 | A3 解析起点、44.54M P、Pool C、双种子、固定 latent 解码及 58M 单流对照 | 闭集双核已定型；主要消融有实际数据 |
| V36 | 131 个训练画派、单参考条件，核心五画派从生成器训练/统计拟合留出 | One-shot 有有效参考控制，但质量明显落后闭集与 StyleGallery 的部分指标 |
| V37 | Reference E 原方续训、反向真实配对、条件反事实、独立 OOD | 两条具体方案均不采用；P 后训练未执行；不能推导所有训练或架构已达上限 |
| 3060 部署 | PyTorch 优化、A0 TRT、Encoder/CFG 蒸馏、Full TRT 候选 | 原 A0 FP16 TRT 已验收；压缩/CFG 蒸馏未获全谱采用；新组合验收需核实 |
| Paper audit | Artist-Holdout、VLM、参考交换、Photo-to-Art、部署审计 | 历史存在 F1 汇总；R3 新增 A2/A3、同参考 V36、B3 析因和 S3 门控。F1历史原spec字节缺失；恢复输入的独立fresh核心9000已生成/原生评分，外部比较继续 |
| Stage1 recipe | 16h 调参队列代码准备及部署尝试 | 负责人确认已因执行不顺停止；没有可作为完成训练的最终产物，不计成绩 |
| R3 3060 S1–S3 | Same150/A2统计、同参考 V36、容量×起点、部署/NS10 审计 | 同参考四臂、2×2 析因及两个 TRT 点已完成；F1已冻结fresh合同并执行，三外部750进入接续队列 |

历史路线不是都要进入正文。正文以最终 V35、V36 为冻结模型，历史实验只在能支持一个受控科学问题时使用。

## 2. 现役系统与训练/推理合同

| 组件 | 冻结设计 |
|---|---|
| A0 Encoder | 34.16M，官方 SD-VAE 编码端；保留精确 latent 合同 |
| ConvNeXt-S3 | 12.35M；灰度语义、PCA32 与逐图 Stiefel 极分解生成 Q32，配合结构条件 |
| E-Core | 11,131,268 参数，一步显式编辑；高内容路径无需加载 P |
| A3 | 解析低频亮度与色度校准；闭集使用目标先验，One-shot 使用参考图统计 |
| P-Core | 44,540,532 参数，C2_44m_q32，锁定 3500-step EMA；用目标草稿、Q32/Y16、目标风格条件完成多步重绘 |
| S10B | 10,657,943 参数，紧凑 Decoder；同 A0 latent 合同，scaling 与 post_quant_conv 只处理一次 |
| 闭集风格先验 | 五画派及 417D、K=8 子风格 bank；输入为已训练目标画派，不等于任意参考任务 |
| V36 P-Core | 45,217,140 参数 + StyleMLP 约 0.936M，1561D→512→256；Reference-A3，无闭集 E |

闭集 E+P 的生成参数共 55.67M；加 S10B 为 66.33M；连同冻结 A0、ConvNeXt 为 112.84M。E 路径若不加载 P，驻留参数另行统计。不能使用 44.54M 代称整套系统。V36 参数账应独立包含 StyleMLP 和所有实际运行组件。

**实际网络调用：** E 为 1 次。最终闭集 P 名义 6 步，首步 midpoint 需要两次四分支调用，实际 P 调用 7 次、28 个 CFG 分支等价评估，加 E 为 29；V35 旧报告的 25 是计数口径错误，以 F0 源码审计为准。V36 6 次三分支调用，共 18 个分支等价评估，不能混为同一个 NFE 定义。解析 A3 不计生成网络 NFE，但其开销计入端到端计时。

闭集锁定调度：`ws_mul=1.0, wc_mul=1.2, dtau0=-.05, alpha_y=alpha_c=1, steps=6`（以 P8 JSON 和实际代码为准）。V36 为 `I2, wj=3.8, wc=1.6, steps=6`。任何部署替换、同旋钮补点必须保持训练/推理合同。

## 3. 最终评测结果：质量不是单一分类率

### 3.1 评测口径

`test750` = 150 源图 × 5 个目标画派；Cross600 为跨画派，Same150 为同画派。对完整且同权重的任务集，All750 = 0.8×Cross600 + 0.2×Same150。DINO-C 衡量与源内容的特征相似度；DINO-S 使用目标画派参考库的 DINO 相似性（需保留具体 Max/Top5 定义），**不是纯笔触指标，也不是指定参考图的相似度**；CSD Top-1 为五分类原型识别，不代表细节重绘成功；LPIPS 为感知差异，不等同于对象几何。各指标相互补充。推理生成端不依赖 DINO；评价端使用 DINO 合法且必须披露。

下表取自统一 comparison.json（P8/P9 最终实测），数值四舍五入；不是把部署质量与历史速度合并的新点。

| 路径 | Cross600 C / S / Top-1 | Same150 C / Top-1 | All750 C / S / Top-1 |
|---|---|---|---|
| E λ=.65 | .7377 / .4583 / 46.33% | .9300 / 100.00% | .7762 / .4903 / 57.07% |
| E λ=.75 | .7204 / .4671 / 45.33% | .9350 / 98.00% | .7633 / .4972 / 55.87% |
| P/E s=.60 | .7813 / .4636 / 38.83% | .8917 / 99.33% | .8034 / .4954 / 50.93% |
| P/E s=.72 | .7133 / .5002 / 51.33% | .8643 / 96.67% | .7435 / .5255 / 60.40% |
| P/E s=.75 | .6875 / .5101 / 55.67% | .8506 / 97.33% | .7201 / .5340 / 64.00% |
| P/E s=.85 | .6514 / .5261 / 57.83% | .8293 / 96.00% | .6870 / .5477 / 65.47% |
| P/E s=1.00 | .5502 / .5597 / 69.67% | .7218 / 94.67% | .5845 / .5780 / 74.67% |
| P/E s=1.25 | .4678 / .5749 / 80.83% | .6217 / 96.67% | .4986 / .5927 / 84.00% |
| P/E s=1.50 | .3435 / .5919 / 91.17% | .5372 / 97.33% | .3822 / .6047 / 92.40% |
| StyleGallery | .6113 / .5604 / 52.50% | .7064 / 96.00% | .6304 / .5797 / 61.20% |
| Qwen-Image-2.1-Turbo | .7016 / .4660 / 42.17% | .8508 / 99.33% | .7314 / .4948 / 53.60% |
| StyleShot (745 valid) | .3569 / .5750 / 92.62% | .5341 / 97.32% | .3924 / .5852 / 93.56% |
| Seedream 4.5 (720 valid) | .7343 / .3885 / 37.33% | .8456 / 93.06% | .7565 / .4306 / 48.47% |
| StyTr2 | .7023 / .4074 / 39.50% | .7985 / 94.67% | .7215 / .4482 / 50.53% |
| AesPA | .6075 / .4661 / 31.00% | .7131 / 92.67% | .6286 / .4983 / 43.33% |

**实测均值判断：** E λ=.75 与 P/E s=.72 的 C、S、Top-1 点估计在两个口径均高于 Qwen；S1 paired CI 后，Cross600 中 P s=.72 的 DINO-S +.0342 [+.0109,+.0554]、Top-1 +9.17pp [+0.50,+17.50pp]，但 DINO-C +.0118 [−.0182,+.0420]；E λ=.75 的 DINO-C +.0188 [−.0122,+.0514]、DINO-S +.0011 [−.0232,+.0241]、Top-1 +3.17pp [−5.50,+11.67pp] 均跨零。只能说点估计高，不能称三指标配对显著支配。P/E s=1.25 在 All750 的 C/S 双轴优于 StyleShot，但 Top-1 更低；两者有效任务数不同，需共同样本重算。强风格 s=1.50 并非纯噪声（单独 tau0=0 的 Cross C=.4295、S=.5883、Top-1=70.33%）。高 Same Top-1 在 s=1.50 仍伴随 Same C=.5372，说明分类正确不是恒等/保真。

### 3.2 与 StyleGallery 的等内容比较

| 口径 | StyleGallery C | StyleGallery S / Top-1 | CLEAVE 闭集插值 S / Top-1 | 差值 |
|---|---:|---|---|---|
| Cross600 | .611335 | .560439 / 52.50% | .539426 / 62.5209% | S −.021013，Top-1 +10.02pp |
| All750 | .630358 | .579737 / 61.20% | .564450 / 70.6034% | S −.015287，Top-1 +9.40pp |

这些是相邻扫描点线性插值的**点估计**。如不同指标分别取两条路径的最优值，不得写成一个真实运行点同时具有这些值。现有外部匹配内容 paired CI 仍缺。All750 缩小 S 差距来自任务构成改变，不是模型改善。两轴 Pareto 支配与三指标联合支配分别定义；吞吐/对数复合图仅补充，需披露 `log C + 0.5(log S + log Top1)` 的定义、时间单位及非同硬件口径。

## 4. 核心机制：已经做完哪些关键消融

### 4.1 Conditioning：选择性去除二阶信息，保留结构

| 表征 | Gram 五分类探针 | Spatial 探针 |
|---|---:|---:|
| 原始灰度 CNX384 | 91.33% | — |
| PCA32 | 95.00% | 82.00% |
| Whiten32 | 95.67% | 81.33% |
| Stiefel Q32 | 20.67% | 76.33% |

对于满行秩的中心化 Z，行极分解 Q=(ZZᵀ)^(-1/2)Z，QQᵀ=I；这支持消除特定二阶 Gram 变化，不支持消除全部画法信息。秩亏与近似 NS10 另需审计。P3/P4 同构重训（44.54M、3500 updates，Stiefel vs Whiten；PCA 对照）在 s100 的 S 增益 seed1 +.0153、seed2 +.0159，Top-1 +4.83/+6.67pp，同时 C 下降约 .03；不能把固定旋钮的风格增益全部称作前沿跃升。匹配 C=.50/.61 时 Stiefel 相对 Whiten S 改善约 .0048/.0033（seed1），在 .70 左右不占优势。Correct/Zero/Shuffle Q32：纯噪声 C .4155→.2515/.2691，s085 C .6734→.6340/.6240。说明语义控制有效且与画法有取舍；空间探针不是纯内容真值。

### 4.2 Trajectory：草稿对编辑的影响远大于仅改变容量

P1 固定 P/噪声/调度的草稿实验：

| 起点 / P 条件 | s085 C / S / Top-1 | s100 Top-1 |
|---|---|---:|
| raw source / correct | .8922 / .4207 / 2.50% | 10.17% |
| source chroma / correct | .8648 / .4262 / 4.50% | 17.17% |
| E draft / correct | .6748 / .5054 / 51.67% | 66.17% |
| E+A3 / correct | .6734 / .5143 / 55.00% | 69.00% |
| correct E+A3 / wrong P | .6795 / .5082 / 48.33% | 53.00% |
| wrong E+A3 / correct P | .6811 / .4675 / 2.50% | 3.67% |
| wrong E+A3 / wrong P | .6727 / .4541 / 1.50% | 2.17% |

正确草稿对比错误草稿在 s085/s100 的 Top-1 差为 +52.5/+65.33pp（P 条件正确）；固定正确草稿、改 P 条件差为 +6.67/+16pp。证明**该调度下**目标草稿与生成条件均有作用，草稿贡献大。不能据此断言所有 P-only、任意积分起点都无法生成。P9c 最终配方的 P-only raw/chroma/A3 另有对照；历史 P7 的 33.5% 不应被写成所有 P-only 的最高上界。

A3 的贡献已做亮度、色度和联合对照；V34 等内容 C=.50/.61/.70 的 S 提升约 .0104/.0107/.0090（对应实验配置，不与后续收益相加）。P9a 高内容补点解决以前曲线端点外推问题，但 E→P 跳变 RMSE=.1935，高于核内 .033–.088。F5 已取消，不能声称无缝连续。

### 4.3 容量、Pool C 与双核分工

- 22.29M→44.54M 的 Q32 P 扩容在强风格区有效，V34 同配方强档 Top-1 约 76%→91.17%。这反驳“容量越大越有害”的一般化命题。
- Pool C 0%/15% 在同构训练下强风格档有益，中档收益小；并非每个点都显著改善。续训 3500→7000 的一次优化器重启实验中 s100 Top-1 69→64%，loss 下降；不能推出所有更长训练都会退化。
- P9e Unified58M（58.04M 单流）与 E+P 55.67M 对照：匹配 C=.50，双核 S=.5690、Top-1=76.47%，单流 self-ep 为 .5612/55.63%。s1.50 时双核 Top-1=91.17%，单流 74.67%，但后者 S=.6004 高于 .5919；单流训练任务与 E 的专门监督并不完全匹配。因此支持当前任务专门化配方，不证明独立参数必然优于任意共享主干。

### 4.4 Decoder：固定 latent 证据最强，机制解释仍有边界

P9b 使用最终 P8 latent，不改生成器。D0=SD-VAE，D1=WikiArt-FT，D2=S10B。

| latent | D0 C / S / Top-1 | D1 C / S / Top-1 | D2 C / S / Top-1 | D2-D0 Top-1 CI |
|---|---|---|---|---|
| E+A3 l090 | .6680 / .4831 / 48.17% | .6032 / .4348 / 50.67% | .6499 / .4923 / 57.33% | +9.17pp [6.50,11.83] |
| P s085 | .6663 / .5183 / 50.50% | .6064 / .4691 / 53.67% | .6515 / .5262 / 57.83% | +7.33pp [4.67,10.17] |
| P s100 | .5615 / .5564 / 58.00% | .5104 / .4886 / 63.50% | .5503 / .5597 / 70.17% | +12.17pp [9.33,15.17] |
| P s150 | .3358 / .5903 / 82.83% | .2950 / .4976 / 80.33% | .3433 / .5920 / 91.17% | +8.33pp [6.00,10.83] |

D0→D2 参数约 49.49M→10.66M（−78.5% 参数，不是 −78.5% channels）；P2 解码计时 74.843→21.820ms，约3.43×，只属于该模块计时口径。D0 HH 约 .0117–.0129、D1 .0032–.0037、D2 .0064–.0070。错误目标反事实在 s100 下错目标遵循 D0 56.50%→D2 71.17%；D2 并非仅偏向固定真实标签。**已证实紧凑解码器整体改变固定 latent 的输出并改善若干目标指标；尚未证实高频能量本身就是源画法、Taylor 剪枝是单一因果因素。** F4 原拟用于方向响应补强。R3取消新增F4中间点全量生成。S3直接复用P9b正确/错误端点和逐任务数据；公共源重建项在方向差中抵消，只有绝对响应/重建损失需要α=0。正文采用已证实的固定latent效应，不以F4缺项阻塞。

## 5. One-shot：真实能力、失败与可研究的边界

V36 训练池 76,319 张、131 画派，统计拟合 76,229 张；Early Renaissance、Impressionism、Minimalism、Rococo、Ukiyo-e 从新生成器训练及相关统计拟合中留出。公共冻结特征、历史 S10B 的训练血缘需独立披露，不将其等同于整套模型完全未见。4090 训练 42k+8k 步；P2 dev Pseudo-Huber .54809→.54806、style delta .0835→.0779。loss 平台与条件响应下降意味着现配方未自然解决编辑，但不证明已达到理论上限。

| V36 P+A3 | Cross C | S | Top-1 | Same C / Top-1 |
|---|---:|---:|---:|---|
| tau=.00 | .5166 | .5016 | 56.17% | .6120 / 82.67% |
| .35 | .5624 | .5047 | 54.83% | .6552 / 86.67% |
| .50 | .6399 | .4836 | 43.83% | .7004 / 90.00% |
| .65 | .7535 | .4541 | 26.33% | .7970 / 93.33% |
| .80 | .8492 | .4156 | 14.17% | .8809 / 96.00% |

以原 StyleGallery C=.6113 为锚，V36 插值 S=.4914（−.0690），Top-1=47.89%（−4.61pp）。**原比较未严格匹配每任务参考实例**（见 §7.3）。闭集 E 草稿 + V36 冻结 P 的 Oracle 在 C=.6117、S=.5179、Top-1=64.50%；说明好草稿可释放现有 P 部分能力；Oracle 见过核心五画派，不进入正式 One-shot，也不是数学上界。V36 在固定 A3/参考的 2×2 因果实验 tau=.50：正确/正确 43.83%；正确 A3/错误 P 19.00%；错误 A3/正确 P 16.17%；两者错误 4.33%。神经条件和解析起点均有贡献。

V37 的两臂均由 4500-step Reference E 续训至 12902（+8402 steps）：

| 实验 | 观测 | 决策 |
|---|---|---|
| E0 原配方 | Seen-Dev 跟随 71.88→93.75%，灰度内容 L1 .03617→.05942；E+P C=.4688–.5645 | 不采用；强编辑代价过大 |
| E1 10k 固定反向代理配对 | E-only λ1 C=.8990、Top-1=3.67%；E+P 匹配 C=.60–.75，S −.0054 至 −.0065，CI 全负；Top-1 −7.66 至 −12.96pp | 不采用；变成保守修复 |
| P4 条件式 P 后训练 | 未通过门槛，未执行 | 不能计作完成 |

监督审计：A 任务代理 latent 搭配目标原画 Q32；A/B/C 对总梯度平均投影约 81.14/18.21/.65%（12 批局部审计）。这提示训练契约和任务构成值得独立研究，不证明因果已经隔离。V37 E1 改了 B 的 proxy Q32 与监督，但 A 捷径仍在。原 16h 计划的 E0/E1/E2、P0/P1/P2 未形成新验收。本文若以闭集为主线，这些训练不是投稿阻塞；若将开放域质量提升为核心贡献，需要独立新计划，而非直接恢复旧队列。

F3：参考交换 200 组跟随 87.5%/92%，100 对内容交换 99%，同色盘全流程 64 组 65.62%；另一固定 A3 定义 78.12%，不得混算。跟随说明输入可区分，仍不足以证明高质量笔触迁移。

## 6. 3060 部署：已完成、已否定与未完成

| 路线 | 已有证据 | 状态 |
|---|---|---|
| Optimized PyTorch | E B1 144.91→111.80ms，P B1 372.73→221.36ms，P B4 322.10→181.98ms；6/6 严格 CI 非劣通过 | 采用 |
| A0-only TRT FP16 | 同轮 E B1 112.56→67.25ms、B4 83.30→61.15ms/img（16.35 img/s，1.362×）；P B4 184.53→160.87ms/img（1.147×）；6/6 质量门通过 | 采用；不是像素完全无损 |
| Fast-5 | s060/s085/s150 通过；s100 Same Δ−1.33pp，CI[-4,+1.33]pp | 不能全谱采用；s100 不确定 |
| enc20（19.23M） | 5297步，decoded MAE255=2.68，E B4 1.11×，1 pass/4 reject/1 inconclusive；高内容 C −.0064 至 −.0092 | 不采用 |
| enc10（11.26M） | 6000步，decoded MAE255=3.22，校准速度较快；未进入完整 test750 | 暂停，不能称正式失败 |
| INT8 PTQ / TAESD | 16 样本下游误差约15.8–16.5 MAE255 | 当前直接替换配方排除 |
| 单分支 CFG 蒸馏 | 2/4 通过，s100/s150 Top-1 −3.17/−7.83pp，B4 1.582× | 不采用全谱替换 |
| F7 新 S10 TRT / A0+S10 TRT / Full TRT | 同轮 B4 E/P：78.580/182.692、63.314/169.037、65.165/143.012ms；控制 86.374/199.886ms | 速度已有，质量状态须以最终产物核实 |

Encoder 负结果与 Decoder 正结果支持**模块敏感性不同**，并非证明任何 Encoder 压缩一定失败。enc20 高内容端退化说明现有蒸馏误差对高保真编辑更重要；不能从不同强度下损伤变小直接推出误差被重绘吸收的机制。R3只用现有六档数据及CI，不新造混合encoder。

| enc20−同轮Optimized | ΔDINO-C | ΔLPIPS | 门控 |
|---|---:|---:|---|
| E l050 | −.0082 | +.0108 | reject |
| E l060 | −.0092 | +.0104 | reject |
| P s060 | −.0066 | +.0052 | reject |
| P s085 | −.0064 | +.0044 | reject |
| P s100 | −.0034 | +.0032 | inconclusive |
| P s150 | −.0009 | +.0009 | pass |

RTX4090 历史闭集 P/E 已加载 RGB→RGB B1=108.7ms，B16=69.82ms/img（14.3 img/s）；V36 B1=127.51ms、B8=71.17ms/img。E 的 33.1 img/s 来自历史路径。均不得写为包含进程启动、编译和模型加载的 process cold。3060 与 4090、host RGB 与 latent hot、批量吞吐与单图延迟必须分别呈现。StyleGallery 历史常驻 LCM 运行约30.4s/img，异硬件记录不可直接宣布严格倍率；已有 3060 runner 可复现。

## 7. 论文审计实际进展与新增风险

### 7.1 数据域与指标

历史 `runs/paper_audit/f1_summary.json` 报告过 F1 Artist-Holdout-750 的 150 源、38 位未见画家、750 全跨画派任务以及 12 臂汇总。其摘要报告 P/E s=.85 C=.7069/S=.5563/Top=63.07%，s=1.00 .5971/.5941/72.40%；One t=.50 .5186/.5334/56.27%，相对错参考 Top-1 差 +44.80pp [40.80,48.80]。但本轮无法取回原始 `artist_holdout_750_spec.pt`、selected records、audit、逐任务评分行、source RGB/raw 和参考 mapping；本地、3060 `/mnt/i` 与 `/mnt/f`、4090 `/root/Workspace` 的定向位置均未找到。故这些只能作为**历史汇总、未以原始冻结合同重新核验**，不得说成本轮完成的独立泛化实测或与外部基线配对结果。若恢复原合同，仍需核验 38 位画家、作品与参考血缘、LPIPS 输入、参考逐任务 SHA，并重算逐任务统计。旧 Work-Holdout-750 多数画家已见（源146/150、参考143/150），不应称 artist-disjoint。

F6 只有照片子集：Part A 30×5=150/臂，Part B 30×4=120/臂（Seedream118有效）；不是完整 P2A-256。One t50 Part A C=.2431/S=.5091/Top=59.33%，内容损伤明显。F1/F6 历史 LPIPS 是否确由修正后的 `/255` 代码生成无法从聚合 summary 判定；在 raw 行和版本化执行记录恢复前将该 LPIPS 标为待验证，不混入新 CI。F6 Identity LPIPS=.6702 是异常证据。仅撤下/核验受影响指标，不将该不确定性推广到走不同代码路径的 V37 或3060结果。

### 7.2 现有 VLM（负责人已核实实际产物）

Qwen3.8-27B UD-Q4_K_S，8 方法×75 题=600 条五轴单图评分。以下为四个轴均值（第五轴 no-layout-leakage 存在饱和，未列）：

| 方法 | 内容 | 参考画法 | 艺术重绘 | 干净度 |
|---|---:|---:|---:|---:|
| CLEAVE-E l075 | 4.640 | 2.187 | 2.627 | 4.027 |
| CLEAVE-P/E s085 | 4.547 | 2.413 | 3.107 | 3.893 |
| Seedream | 4.680 | 1.947 | 2.493 | 4.333 |
| StyleGallery | 4.067 | 2.440 | 2.773 | 3.360 |
| StyTr2 | 4.107 | 1.880 | 2.227 | 3.707 |
| One-shot t50 | 2.920 | 2.467 | 2.640 | 3.227 |

s085 对 SG 20:15，对 One t50 35:2，对 Seedream 9:27，对 E l075 11:23，对 StyTr2 24:12，对 AesPA 30:5（有效非平局计数；各比较分母不同）。总成对记录 213，原双位置目标为 40×6×2=480；实际可复用数须验证 schema、两位置及重复。旧结果无双位置，不构成显著视觉胜出证据。One-shot 内容比 SG 低1.147分、画法高.027，仅是探索性观测，不是同内容、同参考的有效等价检验。

### 7.3 本次源码核查发现：参考输入合同不完全一致

- 原 `sg750_manifest.csv` 是每画派固定一张参考，V36 `eval_v36.py` 使用 `target_id*30+(task_index%30)`。因此原均值表可以比较相同源图/目标画派，但**不能称逐任务同参考图**。
- `f2_vlm_eval.py:132–135,187–192` 使用 V36 轮换参考且将 reference latent 经 S10 解码后展示给 VLM。StyleGallery 等既有输出并不保证以该参考生成。VLM “参考画法”评分可能惩罚使用另一张合法目标参考的模型；综合偏好也受到此问题影响。应将旧 F2 标记为探索性，内容/干净度等较直接维度也只作为有限观察。
- F1 当前 V36 同样按 `target_id*30+(task_index%30)` 选参考。新独立基线使用完整 Artist-Holdout-750，先完成固定的38画家各1图×5目标的190任务中间检查点，不以它替代750，导出明确的逐任务参考 ID、真实原始 RGB、预处理和哈希；保留原750的全局 task_index，核对缓存顺序，避免子集重编号导致参考索引错位。闭集方法只拥有目标画派标签及学习过的先验，评价 movement-level 忠实度；任意参考方法在相同参考条件下才评价 instance-level 忠实度。R3中B2/F1必须计算真实指定原始参考的Inst-DINO-S与Inst-CSD，并以二者为实例主指标；Bank Max-over-30与CSD Top-1仍为画派级辅助。N1类级montage从排除SG固定五张参考及可识别实际输入参考后的原始代表作集合选择，不使用生成结果。

### 7.4 未完成事项（按实际产物，不按计划）

**R3 3060 已完成项（S1/S2/S3）：**

- S1 A2 fixed-point paired comparison：744 项（六种有逐任务行的 baseline 各124项，包含可用 LPIPS），source-cluster bootstrap 2000 次。补充等内容逐 draw bootstrap：P 分支 s=.85→1.00、E 分支 l=.90→1.00 均以 StyleGallery Cross600 DINO-C 为锚、独立分支、不外推；2000/2000 draws 有效。等内容 ΔTop-1 分别 +10.05pp [+7.08,+13.01]、+8.96pp [+5.64,+12.25]；ΔDINO-S 分别 −.0211 [−.0288,−.0136]、−.0628 [−.0702,−.0558]。E 分支 LPIPS 逐行输入缺失，未用汇总值补造。证据：`evidence/a2_matched_content_drawwise_existing.json`、`runs/paper_evidence_r3/s1/paired_test750.json`。
- S1 A3 Same150：36 个本地正式臂或控制臂、127 项相对重建配对；35 臂完整覆盖150源，StyleShot仅149源、严格共有ID配对。DINO-C/S/Top各36臂、LPIPS18臂、灰度SSIM6臂；各自分母明确，冻结历史臂缺失指标保持空值。证据：`evidence/a3_same150_all_local_formal_arms.json`。
- S2 B2：四个 V36 tau 臂各 750 行，逐 task-ID 配对 StyleGallery；原始 SG 750 输出本地/远端 hash 一致，固定 reference RGB SHA 已核验。Cross600 中 tau=.35/.50/.65/.80 的 Instance-DINO-S 相对 SG 分别 −.0739/−.1002/−.1404/−.1802，四个 95% CI 均低于零；等内容提升不代表指定参考实例更像。证据：`evidence/s2_matched_one_instance.json` 和 `runs/paper_evidence_r3/s2/s2_validation.json`。
- S2 B3：.85/1.00 两层四格×750，summary 已按四格原始 `eval.json` 重新计算。s=.85 Top-1 交互 +2.00pp CI [−.17,+4.17]，四指标 CI 均跨零；s=1.00 Top-1 +4.83pp [+2.33,+7.50]、LPIPS +.00173 [+0.00025,+0.00327]，DINO-C/S 跨零。不是跨强度的稳健交互。重算 provenance：`evidence/b3_summary_reconciliation.json`。
- S3：E .75/P .72 A0-only TRT paired quality gate 均 pass；NS10 同原650样本的 FP16特征输入审计和新鲜 full-FP32 ConvNeXt/SVD 对照均已完成，不能把数值审计称为图像质量非劣门。完整 B1/B4 RGB→RGB 速度合同、engine SHA 和质量行见 `evidence/paper_results_r3.json` 与 `runs/paper_evidence_r3/s3/speed_3060_r3.json`。

**F1 约束：** 历史 summary 的 12 臂指标不具备原始身份、逐任务及 reference 合同；本轮没有把它改写成 S1/S2 新结果。原始 F1 资产恢复前，F1 强基线和画家聚类 CI 仍是独立泛化缺口。

F1 源码的 `_summarize_arm` 对 `n=750` 直接汇总并在所有 task rows 上做 source-cluster bootstrap；这不是 38 个画家簇 bootstrap、不是 artist-macro，也没有 canonical 600/150 split。摘要只保留 `n_unique_source_artists=38` 和聚合指标，没有逐任务艺术家/任务/reference hash。故历史数字可作为带边界的背景报告，不支持“本轮已验证 F1 独立外部强基线”或“已完成 38 画家簇推断”。

| 项目 | 状态 | 证据缺口 |
|---|---|---|
| A0 指标/统一数据 | PARTIAL | 闭集行已核验；F1/F6 LPIPS 及 F1 合同不能从历史 summary 重建 |
| A1 外部 paired CI | COMPLETE for six available baselines | SG/Qwen/Hist2Style/StyleShot/StyTr2/AesPA有逐任务固定点；后三种归档合同独立保存；Seedream仍仅聚合 |
| A2 Same150 | COMPLETE for available rows | 36 个臂摘要/分位与127个有效配对；StyleShot149源；历史缺失指标保持为空 |
| A3 VLM | PARTIAL / separate 4090 line | 600 单图+213 单位置成对是历史探索；双位置及新合同 N1 尚未在本轮执行 |
| A4 F4 | FAILED/PARTIAL | schema 错误后恢复受阻，无完整汇总；P9b 固定 latent 已成立 |
| A5 F7 | COMPLETE for S3正文两点；其他组合未门控 | E .75/P .72 A0-only TRT 质量门通过；旧其他组合只有速度记录，不视为质量验收 |
| F5 连续性 | CANCELLED | 不恢复，撤下 seamless 主张 |
| Stage1 16h 训练 | STOPPED | 没有新模型通过正式验收，不记为完成 |

## 8. 科学结论与不成立的更强解释

| 可进入论文的结论 | 不应直接推出 |
|---|---|
| Q32 抑制二阶 Gram 信号，空间控制仍有价值；受控重训在部分工作区间改进质量 | 去除所有风格；每个工作点都改善；极分解在任意秩下唯一 |
| 目标草稿显著影响同一 P 的编辑结果；专门化 E/P 在已测对照中有优势 | 任何单流/共享主干不可能成功；普通 label dropout 必然导致非空目标后验混合 |
| S10B 对固定 latent 有显著输出收益；Encoder 与 Decoder 压缩敏感性不同 | HH 能量就是源纹理；Taylor 剪枝单独因果已证实；任意 Encoder 无法压缩 |
| 闭集系统有很强的质量—效率谱，V36 在未见画派有条件控制 | 所有指标全面支配 StyleGallery；已实现高质量任意参考迁移；所有组件未见核心画派 |
| A0 TRT 在预设阈值下通过非劣验收 | 数学无损；Full TRT 最快配置已验收；异硬件严格加速倍率 |

**R3 论文中心：Stage-Asymmetric Information Control（阶段非对称信息控制）。** 保真编码、商空间条件过滤、目标草稿引导的专门化重绘、紧凑解码构成同一设计原则：把容量分配给目标画法生成，把约束施加于源画法泄漏通道。保留 Real-Time 标题与强系统叙事。编码器压缩负例与解码器受控正例是反向证据，不是普适容量定理。正文篇幅及最终表述见 [02](02_PAPER_REWRITE.md)。

## 9. 证据索引（固定仓库快照）

- [V35 最终报告及 P0–P9 索引][v35]；[P8 JSON][p8]；[P9 JSON][p9]；[Stiefel P3][p3]；[双种子 P4][p4]。
- [Cross600 / All750 比较 JSON][compare]；[比较协议说明][protocol]；[StyleGallery 原评分][sg]；[Qwen 原评分][qwen]。
- [V36 报告][v36]；[V37 结果][v37]；[V37 训练审计][v37audit]；[One-shot vs StyleGallery][onesg]。
- [3060 PyTorch 结果及 Fast-5 更正][opt]；[3060 蒸馏 JSON][distill]；[论文审计最新阶段结论][post]；[F0 合同审计][f0]。
- [论文源码][paper]；[旧宏定义][macros]；[F1 源码][f1]；[F2 源码][f2]；[双位置判决器][vlm]；[F4 源码][f4]；[F6 源码][f6]；[F7 源码][f7]；[V36 参考索引源码][v36eval]；[SG 参考 manifest][sgman]。

[v35]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/archive/historical/v35/V35_FINAL_REPORT.md
[p8]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/archive/historical/v35/data/p8_final_report.json
[p9]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/archive/historical/v35/data/p9_paper_audit_report.json
[p3]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/archive/historical/v35/data/p3_stiefel_poolc_report.json
[p4]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/archive/historical/v35/data/p4_seed2_report.json
[compare]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/performance/protocol_comparison/comparison.json
[protocol]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/performance/protocol_comparison/README.md
[sg]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/baseline/StyleGallery/eval_stylegallery.json
[qwen]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/baseline/QwenImage21Turbo/eval/eval.json
[v36]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/one-shot/V36_CLEAVE_ONE_REPORT.md
[v37]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/one-shot/V37_RESULTS.md
[v37audit]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/one-shot/V37_PLAN_AND_AUDIT.md
[onesg]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/one-shot/ONE_SHOT_VS_STYLEGALLERY_SUMMARY.md
[opt]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/system/optimization/RESULTS.md
[distill]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/performance/data/3060_distillation_summary.json
[post]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/system/paper-audit/POST_12H_CONCLUSIONS.md
[f0]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/system/paper-audit/F0_PROTOCOL_AUDIT.md
[paper]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/icme2027/paper.tex
[macros]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/icme2027/macros.tex
[f1]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/f1_artist_holdout.py
[f2]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/f2_vlm_eval.py
[vlm]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/vlm_pairs.py
[f4]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/f4_decoder_encoder_asymmetry.py
[f6]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/f6_photo_to_art.py
[f7]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/paper_audit/f7_3060_audit.py
[v36eval]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/exp/v36_art_foundation/eval_v36.py
[sgman]: https://github.com/KiritoFD/WEAVE/blob/3df7fa01bf7a3e9b76c1232d54fb872bdc1c2bd4/docs/baseline/StyleGallery/sg750_manifest.csv

## R3 3060 本轮补充审计（2026-11-29）

本轮补充统计均复用既有 3060 逐任务输出，没有新增 GPU 生成。B2 同参考与等内容配对结果、以及评分路径修正见 [REVIEW_S2](REVIEW_S2.md) 和 `evidence/b2_equal_content_instance.json`。比较统一采用 center-crop RGB512/bilinear 与同版裁判；旧 StyleGallery 汇总使用不同打分路径，不能与这批逐任务数混用。B3 八臂主效应、source-follow 与共同 C 支持范围见 `evidence/b3_effects_existing.json`：Cross600 四分支没有共同内容区间，因此未外推等内容析因。

F1 的 LPIPS 修复、原参考合同导出、行级 source/artist 统计入口已实现，位于 `exp/paper_evidence/lpips_repair.py`、`f1_reference_contract.py`、`f1_statistics.py`。9 个针对性测试通过。后续定向找回 V36 eval-assets cache、同语义 I/F curation manifest 和原序4,400训练ID；原 F1 spec/audit/raw仍未找到，不能继续写“V36 cache缺失”。原选择脚本与Git `3df7fa01`字节一致，用原固定seed和两套输入分别得到相同150源顺序、38画家、29画派和零重叠audit。候选作品身份SHA（不含平台path）为 `f4ead8561aff7c95eb4c15600ef14f325cf1b942c8e53f4ca08fb7201fac422f`。因此已在独立 `rebuilt_v1` 目录完成确定性重建后的新F1 9,000生成和原生评分；旧summary仍是未经原逐任务合同复核的历史数据，不与新结果混合。

新增归档基线评分保留2,245张原JPEG，StyleShot745、StyTr2/AesPA各750。P等内容相对StyTr2 ΔS+.08988 [.07965,.09979]、Top+15.30pp [10.46,19.99]；相对AesPA ΔS+.07350 [.06287,.08380]、Top+31.74pp [27.28,36.05]、LPIPS−.06153 [−.08073,−.03949]。StyleShot P只有1817/2000有效draw（90.85%），仅描述；E无括区。分母/CI/合同见 [S1报告](REVIEW_S1.md)、[归档比较](evidence/baseline_comparisons.json) 和 [等内容](evidence/baseline_equal_content.json)。统一Pareto仅加入完整StyTr2/AesPA点，重评分合同独立标记，不拼接旧前沿。

S3 full-FP32数值对照完成650/650：相同FP32输入NS10−SVD极因子RMSE均值5.118e−5/P95 9.135e−5；部署FP16+NS10对full-FP32精确路径均值.004296/P95 .009276/max .063106，650均满秩，无nonfinite。原650身份及SHA一致；C64/Y16零latent控制不能当真实latent质量。87.46秒单次运行、峰值分配0.476GiB。详见 [S3报告](REVIEW_S3.md) 与 [数值摘要](evidence/ns10_full_fp32_summary.json)。P9b方向差不支持“目标区分增强”，只保留固定latent目标Top-1收益。
