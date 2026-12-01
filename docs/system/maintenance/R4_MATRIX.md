# R4.1 原方案逐项覆盖与补全清单

> 历史覆盖审计：下文以2026-11-29 21:01的先导队列为对象，RUNNING/PENDING等用语只描述该时刻，不能据此续开实验。后续R4.1结果已单独归档于[2026-11-30完整报告](../../performance/protocol_comparison/r4_recipe_tuning_20261130/R4_RECIPE_TUNING_20261130.md)，本页保留原审计判断，不回填成最终队列状态。“本地工作副本”源码另行整合，本次只归档文档和声明式配置。

更新：2026-11-29（Asia/Shanghai）。维护入口：[PLAN](PLAN.md)；执行入口：[runbook](../optimization/training/R4_1_IMPLEMENTATION.md)。

## 1. 对账依据与结论

已完整逐行阅读用户附件 `CLEAVE_R4.1_4090_16H_RECIPE_TUNING.md`（643 行；本页以其章节号、原 ID 和行号定位），对照 原队列 ARM_PLAN/执行器（`exp/r4_recipe_tuning/runtime/queue.py`，本地工作副本）、[候选配置](../optimization/training/r4_config.json)、配置类（`exp/r4_recipe_tuning/config.py`，本地工作副本）、评测适配器（`exp/r4_recipe_tuning/runtime/evaluation.py`，本地工作副本） 和 E/P 训练器。**本页审计的是既有主队列，不预先认可正在开发的 continuation matrix/runner；后续实现与新实测须另记，不回填成旧队列已完成。**

主代理提供的最后状态为 **2026-11-29 21:01：15 DONE / 1 BLOCKED / 1 RUNNING / 12 PENDING**；`R3-E-StyleRamp` 运行，原队列保持长跑，累计硬截止为 **2026-11-30 10:59:25+08:00**。本次没有重新 SSH 验证，表中运行状态均限于该快照。

**结论：当前 29 行队列是先导覆盖，不是原方案的完整 16h 研究矩阵。** 它覆盖了 R1 调度、P F0–F4/J1、部分 E 修正与少量优化器先导；大量核心对照、基座选择、Muon 实际标定/训练、同轨迹权重比较及 R6 联合验收缺失。不能把 `wall_hours=16` 或提前耗尽静态 arm 列表解释成计划完成。

状态用语：**已测**＝给定状态快照中 DONE，不代表有收益；**实现**＝存在被执行器调用的路径；**helper**＝函数存在但无正式排程/验收；**占位**＝有 arm 名但 `implemented=false`；**遗漏**＝原队列无对应项；**条件**＝原方案允许按明确证据不执行，必须保存判据与原因，不能用未实现替代科学诊断。

## 2. 阶段预算必须保留

原 §1（44–57 行）、§6.7、§7.4、§8、§9.2：

| 阶段 | 方案预算 | 累计 | 当前覆盖与必须保留的工作 |
|---|---:|---:|---|
| R0 资产/基线/吞吐/数值合同 | .75h | .75h | 资产与三档原模型有实测；真实梯度/教师诊断、计时与完整日志合同不能由 asset preflight 代替 |
| R1 冻结推理 | 1h | 1.75h | λ/τ 先导已测；A3 与选择锁定尚有缺口 |
| R2 P 目标/实现修正 | 2.75h | 4.5h | F0–F4/J1 已测，但 J1 无同 N 的 J0，F5/F6/F7/J2按原优先级和诊断补/明确跳过 |
| R3 E 目标/实现修正 | 2.5h | 7h | 仅 F0/cap/StyleRamp 不足；必须补教师诊断与首要 F6b-S，或凭原方案判据调整优先级 |
| **R4 P 优化器/LR/调度/平均** | **3h** | **10h** | 保留独立搜索；不把两侧 LR +错误 beta +占位 Muon 算完整阶段 |
| **R5 E 优化器/LR/动量/平均** | **3h** | **13h** | 保留独立搜索；E 的正确高 LR/动量候选必须与原 E 和同配方控制比较 |
| R6 延长/条件教师/联合验收 | 3h | 16h | 必须有实际 executor、完整工作点和 2×2；教师训练可条件取消，R6不能整体空置 |

预算和为 `.75+1+2.75+2.5+3+3+3=16h`。这是各阶段上限及探索分配，**不是必须空等满 16h**；提前完成需在阶段内补有依据候选，再进入下一阶段。尤其 R4+R5 六小时不可被前段挤掉，也不可因静态先导表很短而直接取消。若某臂 BLOCKED，应按 §9.2 转给可执行优先项/最优加深，并记录时间转移。保留最后 20–30min 完成评分、checkpoint 和报告。

原 R4 子预算：LR/权重类型 1h；Burn0/beta/schedule .75h；Muon .75h；参数组/高 t/加深 .5h。原 R5：LR/权重类型 1h；Burn0/beta/schedule 1h；Muon/参数组 .75h；加深/分组/λ 采样 .25h。

### 2.1 当前快照逐阶段 coverage（15/29 DONE不是16h完成）

| 原阶段 | 当前 resolved 行 | 21:01快照 | 阶段覆盖边界 |
|---|---|---|---|
| R0 | preflight、P/E original | 3 DONE | 有资产与三个先导档；不等于完成50-update稳定吞吐、梯度/教师诊断 |
| R1 | legacy、lambda、tau0、both；A3-hard/shrunk | 4 DONE；2 A3排除未入resolved plan | 调度评测已做；A3需要旧K8成员身份，不能拿最近原型替代；另缺明确采用selection artifact |
| R2 | P-F0/F1/F2/F3/F4/J1 | 6 DONE | 覆盖首要Y/SWD/skip/p=.5；F5/F6/F7/J2无arm；J1=500而F3=600，缺同N-J0 |
| R3 | E-F0/Cap/F6b-S/StyleRamp | 2 DONE、1 BLOCKED、1 RUNNING | E端点/Haar诊断和F6b-S未完成；StyleRamp仍运行 |
| R4 | P-LR-low/high/Burn0/Beta/Mu-Rel1 | 5 PENDING | 三小时优化器研究尚未开始，Burn0/Beta当前实际recipe不能算同配方控制；Muon占位 |
| R5 | E-LR-low/high/Burn0/Beta/Mu-Rel1 | 5 PENDING | 三小时优化器研究尚未开始；需补方案内beta及正确的条件性LR上界，Muon占位 |
| R6 | winner-extension/joint-eval | 2 PENDING，均`implemented=false` | 无executor；队列在时间上到R6不代表实际完成续训、教师判断或联合矩阵 |

resolved config共29行：15 DONE + 1 BLOCKED + 1 RUNNING + 12 PENDING；两条A3因 `p_a3_router=false` 未进入resolved列表。动态续接若完成新臂，应按时间戳追加新snapshot和真实行映射；不得将仍在运行或仅标PENDING的arm计为完成。

## 3. R0：基线、诊断与共同合同

| 原章/要求 | 当前映射 | 覆盖判定与后续要求 |
|---|---|---|
| §2.1 原 E/P EMA、S10、旧池/Q32/K8/core/train split/ID/hash | `R0-preflight`、`assets.inspect_assets` | 已测资产加载及 EMA strict。当前 preflight 主要为路径/hash/schema，不能证明全部训练 ID、raw 对应及 membership 已审计；由资产审计补报告 |
| §2.1 缺资产的处置 | 资源门禁/占位 | 可转另一核优先项，明确 BLOCKED；禁止伪造池、最近原型标签或以 reconstructed RGB 冒充 raw |
| §2.2 各臂实际 config、init/asset/protocol hash | queue/config、trainer recipe/resume | 部分实现。每臂最终需实际生效配置，不能只记录未被 executor 采用的顶层默认值 |
| §1 R0 计时：各核50更新、一个完整750点、初始化/稳态、20%余量 | 主队列无单独 profile arm | **遗漏独立诊断排程**；已有先导实际时间可复用，但要拆 burn/updates/init/generation/eval/I/O/SWA，E不能套 P 时速 |
| §2.3 原权重重评 | `R0-P-original`、`R0-E-original` | 已测 P `.60/.85/1.25`，E `.50/.60/.75`；这些是先导基线，不是最终完整曲线 |
| §0.1 强端保护 | 无 E `1.00` /P `1.50` 常规点 | 最终必须补 E1.00/P1.50及更密工作点，三档先导不能证明强端未遗忘 |
| §2.3 同 task/seed/noise/S10、无 Same bypass | evaluation/已有正式 eval | 原执行路径有完整750计数检查；最终仍需 canonical 唯一 task ID 和 Cross/Same/All 分列 |
| §2.3 合法训练目标与裁判隔离 | 训练目标、独立裁判路径 | 保持；禁止用 DINO/CSD/CLIP/LPIPS 裁判梯度选训练方向 |
| §2.3 梯度/曝光/clip/update RMS/τ桶/计时诊断 | helpers、训练日志 | **未见完整 `grad_diagnostics.jsonl` 正式采集矩阵**；loss、单个 grad norm 不能代替分支 norm/cos、clip fraction、各层相对移动 |
| §2.5 burn25+warm50 | P/E 训练器、Burn0 arms | 默认路径实现；Burn0必须匹配其余全部因素与真实更新数；额外无burn+25真实更新为预算允许的等计算对照 |

§2.4 十类数值合同应分别有证据，不能以 CPU toy 通过替代实际端点/资产门禁：

| 原编号 | 对账范围 | 当前判定 |
|---|---|---|
| 1 EMA strict/初始前向复现 | R0加载、P/E trainer tests | strict已核；完整原前向 parity需保存固定实际输入证据 |
| 2 micro32/64 full-batch Y梯度 | `test_pcore.py`、P step | helper/test已有；与真实 dropout/coarse RNG 固定的GPU小批合同分列 |
| 3 sampler无重复/类别Pool曝光 | `test_core.py`、selector | helper/test已有，真实累计曝光仍须采集 |
| 4 cap/合并/clip/step/EMA顺序 | E/P tests | 路径与toy校验存在；真实共享层 norm/cos仍需实测 |
| 5 完整resume parity | checkpoint/CPU训练测试 | 已有toy覆盖；正式恢复包含所用scheduler/采样/平均窗口，不混作原2800/3500步resume |
| 6 Muon矩阵/参数划分/Relative RMS | optim helpers/tests | helper不等于已跑正式优化器；待全目标shadow标定与真实臂 |
| 7 P Jacobian forward/clamp/grad | objectives/P tests | helper存在；p=.5训练已测但缺公平同N J0、τ分桶诊断 |
| 8 E端点/mode/alpha/能量/feature/RNG | energy、endpoint helpers | 有helper不等于真实旧池端点parity；这是 F6b-S 开跑前应补的合同 |
| 9 burn零位移/buffer/moments/RNG | optim/tests | 已有CPU证据；早期0–100 RMS与匹配Burn0仍必须完成 |
| 10 Tail-SWA窗口/计数/resume | `TailSWA`/tests | 累计/保存实现，不代表 online/EMA/SWA 的正式质量比较已完成 |

## 4. R1：冻结推理及采用门

| 原章/原项 | 当前 arm | 性质/当前状态 | 完成条件或可省略依据 |
|---|---|---|---|
| §3.1 A3 class | 原 P 基线/legacy | 必需控制，已测 | 与 K8 臂固定相同 P/E/noise/route/档位 |
| §3.1 K8-hard | `R1-A3-hard` | 占位，`p_a3_router=false`被排除 | 必须先核原KMeans35 seed/core180/归一化/簇索引及真实成员；不可用最近原型替代 |
| §3.1 K8-shrunk | `R1-A3-shrunk` | 同上 | 计数 `n/(n+10)`、空簇回class；membership不可恢复可科学BLOCKED并保留class，但应主动审计资产 |
| §3.1 最佳K8 alpha_y=.5/c=1 | 无 arm | 可选扩展 | 仅最佳K8小簇过对齐等证据支持时做 |
| §3.2 legacy/Sλ/Sτ/Sboth | 四个`R1-schedule-*` | 已测 `.105/.115/.130/.135`（实际knob为1.05/1.15/1.30/1.35） | 不改变其它CFG/gamma/layout；CPU `.50:.005:1.50` anchor/boundary检查与±.01连续性诊断分列 |
| §3.3 matched-C采用、锁定A3/schedule | 无 selection artifact | **遗漏** | 产出独立 `best_inference.json`，后续固定同合同；如新schedule只改善控制却损质量，保留可选profile而非强制采用 |

## 5. R2：P目标修正矩阵

全部从原C2 EMA重新起步，AdamW `1.5e-5/(.9,.99)`、burn25/warm50、同正式N/随机流。F臂N600可同组统一减400；J臂400–600，但对比J0必须同N。

| 原 ID/章节 | 当前映射 | 优先级/当前覆盖 | 必须补或允许省略的判据 |
|---|---|---|---|
| P-F0 §4.5 | `R2-P-F0` | 必做原micro/first6/src控制，DONE600 | 同时对比原C2零更新，不能仅赢退化控制 |
| P-F1 | `R2-P-F1` | 必做full-batch/first6/src，DONE600 | 保持原拼接顺序，shuffle非分母修正替代品 |
| P-F2 | `R2-P-F2` | 必做full-batch/random6/src，DONE600 | 真实五派+Pool曝光与无放回诊断 |
| P-F3 | `R2-P-F3` | 必做full-batch/stratified6/src，DONE600 | 若弱于random6，后续候选可选random6但须配套控制 |
| P-F4 | `R2-P-F4` | F4或F5至少一项，skip_pool，DONE600 | 对照采用同SWD基座，明示有效Y样本量改变 |
| P-F5 | 无arm；trainer有`r4_y_mode=real` | 有预算/目标冲突诊断择优，遗漏排程 | 300真实Pool对的Y/PHuber梯度cos与L1诊断支持时补；F4完成不等于F5已做 |
| P-F6 | 无arm | 条件，遗漏 | 半数Pool C用配套合成源Q32；需原pair源ID/固定PCA/S10与Q差诊断，不线性混Q |
| P-F7 | 无arm | 条件次要，遗漏 | coarse noise由`.10(1−γ)^2`改线性；先诊断实际噪声，优先级低于J1/J2和有依据F6 |
| P-J0 §4.3a | F3可作p0基座，未单列 | **当前不公平：F3=600，J1=500** | 补p0同500步checkpoint/评测或统一N；不是比较不同训练曝光 |
| P-J1 | `R2-P-J1` | 核心p=.5，DONE500 | 需12–24训练更新τ桶诊断、同N J0；不能预先判胜然后硬锁R4 |
| P-J2 | 无arm | p1扩展，遗漏 | J1获益**或R2时间充足**应优先于无异常F7；失败可保持p0，但需已测支持 |
| §4.4 300Pool对诊断 | 无正式arm | **遗漏诊断排程** | L1、主/辅grad norm/cos，ER/Uki分组，决定F4/F5/F6优先级 |
| §4.5 correction选择 | 无selection artifact | **遗漏** | 明确正确分母/SWD/Y/是否Jacobian最优合同；不是把所有变更强制全收 |

## 6. R3：E目标修正矩阵

基座：原E EMA初始化online/EMA，新AdamW `3e-5/(.5,.99)`、WD1.5e-4、adv0、burn25/warm50、eff96、micro32、clip1.5、EMA.994；500步或同组统一300–400。无旧D时不假装精确GAN续训。

| 原 ID/章节 | 当前映射 | 性质/当前覆盖 | 必须补或允许省略的判据 |
|---|---|---|---|
| E-F0/E-B0 §5.1/5.5 | `R3-E-F0` | 必做无GAN/原插值控制，DONE500 | 与原E零更新对比，不能只比较谁退化较少 |
| E-F1 raw50 §5.2 | 无arm；recipe支持input_domain | 首选输入域候选，缺排程 | 先300训练图raw/rec C64/Q32/encoder域差；**无强域差或raw映射无法确认允许省略并记证据** |
| E-F2 raw100 | 无arm | 扩展 | raw50/域差有支持；Q异常补C64raw+Qrec诊断，不同时换latent/teacher |
| E-F3 cap.35 §5.3 | `R3-E-Cap` | DONE500 | 当前在rec/原靶子，非自动“已选域”；先16–32批g_lat/g_pix/cos/clip，cap不binding可不继续扫 |
| cap.60 | 无arm | 必要时条件扩展 | .35确有约束且过强等证据，不能无依据大网格 |
| E-F4 pixel8 | 无arm；recipe pixel_count支持 | 扩展 | 与cap单因素分离；4×2按8总均值，不把解码耗时当完整反传代价 |
| §5.4.1 教师频带诊断 | energy helper，无正式300pair arm | **核心诊断遗漏** | hiC/hiS/mode/alpha真实映射，LH/HL/HH rho/能量/亏损，latent与S10 RGB分别测 |
| **E-F6b-S** §5.4.2 | `R3-E-F6b-S` | **第一优先，BLOCKED占位** | S仅改style端点重心，**Haar保持原式**；不能因endpoint-Haar未实现阻塞S。recipe中已有endpoint选择/feature目标路径；需核旧mode3索引、端点/alpha一致和逐样本forward-gradient parity、独立RNG。亏损小或E已超过目标高频才可降低优先级，并要有实际诊断 |
| E-F6b-H | 无arm；trainer/objectives有独立`haar_target`路径 | 有预算/诊断支持 | 独立端点RMS Haar，保持LH/HL/HH1/1/.5和外部.20；新代码路径不在旧ARM_PLAN队列中，不能算旧队列已接线/已测 |
| E-F6b-SH | 无arm | 条件组合 | S/H两方向分别获支持后组合；不可直接当S的前置必需项 |
| E-F6b-D | 无arm | 条件 | 与S同目标确定性双端点；若S用Bernoulli，按方差证据/预算补确定性比较 |
| E-F6b-R/E-F6 | 无arm；HuberRelax helper/recipe | 原方案保留的独立中段对照 | 两者同一变化不重复开。主回归持续冲突或F6b后受限则提高优先级；不是无条件取消 |
| E-F5 StyleRamp | `R3-E-StyleRamp` | RUNNING500 | 当前原插值目标，必须明确解释受限；若F6b胜，需在该已选端点合同下匹配控制 |
| E-F7 LCNRelax | 无arm；helper有 | 扩展 | 已选基座，固定GSS1.6，只改LCN bump；次于F6b与独立主问题对照 |
| §5.4.2 mode2/LL-only/smooth门 | 无arm | 扩展 | mode3获益后低λ仍弱，或回归确实阻碍纹理；不能一上来同时换目标和权重 |
| §5.1 GAN适配 | 无arm | 条件 | 旧D同run可恢复才设原GAN；否则若无GAN普遍退化，R6考虑共同D100热身+ramp100/小权重独立控制 |
| §5.5 E correction选择 | 无selection artifact | **遗漏** | 锁定input/cap/pixel/texture/midloss再进入R5；raw100/pixel8/LCN可延后，不能只用未实现解释省掉所有核心修正 |

## 7. R4：P优化器与超参数（保留3h）

前置 §6：固定R2已选loss/条件/SWD/Y/Jacobian/batch和R1推理合同；所有新臂仍从相同原C2 EMA开始，L*、beta及控制由已验证selection锁定，不是沿另一个候选继续串接。

| 原 ID/章节 | 当前映射 | 原优先级/覆盖 | 补全与公平性 |
|---|---|---|---|
| P-O0 §6.1 | 可复用匹配R2 | 必需控制；**当前无明确选中arm** | N600、LR1.5e-5、(.9,.99)、同已选recipe；匹配才可复用 |
| P-O1 LR5e-6 | `R4-P-LR-low` | 必做LR一侧，PENDING600 | 当前硬编码stratified+p.5，须先证明这是已选基座 |
| P-O2 LR3e-5 | `R4-P-LR-high` | 必做LR另一侧，PENDING600 | 与O0/O1同目标同N |
| P-O3 LR6e-5 | 无arm | 条件上界 | 低LR欠更新才400–600，不默认重复P5已退化热恢复 |
| P-Burn0 §2.5/6.2 | `R4-P-Burn0` | 必做，PENDING | **当前缺swd/jacobian字段，执行器退回first6/p0**，和两LR臂不是同配方；需最佳LR同recipe Burn25控制 |
| P-O4 beta(.85,.99) | 无 | 有依据的beta主候选 | 与O5按梯度方差/跨步角选一优先，400–600同N |
| P-O5 beta(.95,.99) | 无 | 同上 | 不是所有beta必全网格；但至少一个**方案内**beta+理由 |
| P-O6 beta(.90,.995) | 无 | 二阶候选优先扩展 | 同最佳LR/recipe；§6.2优先两臂（一个beta1方向+beta2），阶段余量足须补 |
| 当前 beta(.5,.99) | `R4-P-Beta` | **非原方案P常规beta候选**，PENDING | 只能另列探索，不能抵充O4/O5/O6；并且当前退回first6/p0 |
| P-T1 §6.3 | 无 | 条件：已获支持optimizer后 | 20%U0-.3+80%U.3-1，与Uniform控制；改变目标曝光要明示 |
| P-T2 | 无 | 条件 | 80%Uniform+20%U.75-1；最多挑有依据1–2个T项 |
| P-T3 | 无 | 条件 | 隔步SWD6→8，窗口/比例固定 |
| P-T4 | 无 | 条件 | 隔步6→每步3，六组轮换；不是严格等梯度剂量，可另.125比例控制 |
| P-T5 | 无 | 条件 | 窗口.60-.95→.65-.95，必要时.75-.95；Jacobian固定 |
| P-T6 | 无 | 条件 | 辅梯度比.25→.20或.35，按norm/cos择方向 |
| P-G0 §6.4 | uniform AdamW | 必需匹配控制 | 同L*、同已选recipe，逐参数唯一分组/名称/RMS清单 |
| P-G1 | 仅参数分组helper，无正式arm | **首选分组候选，缺失** | body1.5L*、condition/io_norm .5L*；记录真实全局/层剂量 |
| P-G2 | 无 | 条件 | G1欠移动且稳定，body2L* |
| P-G3 | 无 | 条件反证 | 仅条件响应不足，condition2L*、bodyL*、io_norm.5L* |
| Mu-Rel1 §6.5 | `R4-P-Mu-Rel1` | **主候选占位**，PENDING后会BLOCKED | 实际目标的AdamW shadow10–20步+burn标定η_ref，独立Muon burn；至少一核必须完整AdamW–Rel1同N比较 |
| Mu-Std | 无 | 重要、预算允许优先扩展 | 同共同矩阵聚合RMS对齐；无Std不能宣称Relative-RMS单独因果 |
| Mu-Rel0.5 | 无 | 条件 | 稳定性/低剂量，通常排Std之后 |
| Mu-Rel2 | 无 | 条件 | 仅明显欠更新证据；不借用E标定数 |
| Constant vs cosine §6.6 | helper `matched_cosine_peak`，未接队列 | 优先1臂，缺排程 | 同burn/warm，离散名义LR剂量匹配、稳定峰值上界；或注明同peak剂量更低 |
| online/default EMA/Tail-SWA | 每臂保存，默认只评final EMA | **核心质量比较遗漏** | 至少LR最优两轨迹同N完整三档，Tail stride10/N0/count可追溯；保存文件不等于已比较 |
| 高beta/快EMA、WD1e-3 | 无 | 条件扩展 | 仅长轨迹漂移/拖尾/余量支持；额外EMA须真实逐步维护 |

## 8. R5：E优化器与超参数（保留3h）

前置 §7：固定R3选定input/cap/texture/midloss/旧teacher/adv0；每臂从原E EMA独立起步。E的L*与η_ref独立于P。

| 原 ID/章节 | 当前映射 | 原优先级/覆盖 | 补全与公平性 |
|---|---|---|---|
| E-O0 LR3e-5/(.5,.99) | 可复用匹配R3控制 | 必需、未明确selection | 只可复用完全同recipe/N500；同时报告原E零更新 |
| E-O1 LR1e-5 | `R5-E-LR-low` | 必做一侧，PENDING500 | 当前默认rec/original/no-cap，未继承R3选中配置 |
| E-O2 LR6e-5 | **无对应arm** | **优先必测另一侧遗漏** | 不能以当前1e-4高臂替代 |
| E-O3 beta(.85,.99)@L* | 无 | 优先动量主候选遗漏 | 与E-Burn0/Burn25之后的最佳LR匹配控制 |
| E-O4 beta(.90,.99) | 无 | 条件扩展 | O3或梯度噪声证据支持后 |
| E-O5 胜beta1/.995 | 无 | 条件扩展 | 二阶时间尺度，400–500同N |
| E-Burn0 §7.2 | `R5-E-Burn0` | 必做，PENDING | 同正式随机流、L*/beta/input/loss/数量；当前无selected recipe继承 |
| 当前 E-LR-high=1e-4 | `R5-E-LR-high` | **仅条件上界，非E-O2**，PENDING500 | 原§7.1只在所有小LR欠更新/无漂移时300步短臂，当前无诊断硬跑500不符 |
| 当前 E-beta=(0,.99) | `R5-E-Beta` | **非原方案E-O3/O4候选**，PENDING | 可另列探索，不抵充.85/.90的动量研究 |
| E-G0/G1 §7.2 | grouping helper，无arm | G0控制；G1优先候选遗漏 | body1.5L*、condition/io_norm.5L*；反向condition2L*须条件证据 |
| E-Mu-Rel1 | `R5-E-Mu-Rel1` | 主候选占位 | 独立shadow/分组/η_ref，P质量负例不自动排E；若工程成本过高可只一核完整，但两核都占位不能算完成 |
| E-Mu-Std/Rel0.5/Rel2 | 无 | 依§6.5条件 | 优先Std、再低剂量；Rel2仅欠更新 |
| E online/EMA.994/Tail-SWA | 保存但默认只测EMA | **最优两轨迹三者质量比较遗漏** | 同N/same evaluator；快/高EMA只有逐步维护才算 |
| E cosine §7.3 | generic helper，无arm | 条件优先：高LR稳定后期退化 | 同名义LR剂量，不把小剂量误归因曲线形状 |
| E λ样本预算 §7.3 | 无 | 条件扩展 | 中段仍弱：25% .45、25% 1、20%低、30%高（新增10pp来自.45-.75）；与StyleRamp不同因素 |
| early sensitivity §7.1 | 无完整采集arm | 必需诊断/选择依据 | 每200步固定训练源λ.5/.6/.75输出位移、条件差、teacher error与梯度cos；不只看loss |

## 9. R6：续训、条件教师与联合验收（3h）

| 原章/原ID | 当前映射 | 覆盖判定 | 完成或可跳过的规则 |
|---|---|---|---|
| §8.1 每核≤1优胜自然延长 | `R6-winner-extension` | `implemented=false`，**占位且无executor** | 从本轮完整resume保留optimizer/RNG/scheduler/burn/SWA，不重启warmup；总1000–1600（P最多2000/E最多1500）；无优胜可按§7.4转教师/GAN/更有信息量候选，须写选择证据 |
| §8.1 milestones | 无 | 遗漏 | 600/800/1000/1200/1500/final完整三档，连续两次前沿退化停止；新尾窗需单独注册，不按新N重算旧LR或偷换SWA窗口 |
| §8.2 300训练pair教师上限探针 | 无teacher/正式arm | 条件主分支，遗漏 | 固定原索引/每目标60，对hiC候选s.60/.65/.72、hiS1/1.15/1.25；统一端点规则，不逐图裁判选优 |
| §8.2 全新/混合端点池 | 无 | 条件，可科学取消 | 只有新端点在内容/风格/结构与单调性上有清楚优势才完整7500行/12000cross端点；无优势可保旧hiC/只换hiS/取消 |
| §8.2 同预算旧/新教师E训练 | 无 | 条件 | 原E EMA+同R5最优optimizer/loss各400–600；合格旧目标控制可复用；没全池/没对照不冒称监督修正成功 |
| §8.2 替代GAN/独立新teacher研究 | 无 | 条件 | 无旧池需明确无原监督对照；无GAN普遍退化/teacher不更好才优先D共同热身适配；两核已有强改进可直接组合 |
| §8.3 B00 原E+原P | `R6-joint-eval`内应实现 | **占位，无executor** | 同R1锁定合同完整基线，不能简单复用不相同schedule结果 |
| §8.3 B10 新E+原P | 同上 | 遗漏实际组合 | 切E重新生成草稿，不拿旧E缓存冒充 |
| §8.3 B01 原E+新P | 同上 | 遗漏实际组合 | 相同新P/固定E，分离P自身收益 |
| §8.3 B11 新E+新P | 同上 | 遗漏实际组合 | 若分布冲突可独立采用；即使retain_original也要诚实保留tested identity，不伪造新胜者 |
| §2.3/8.3 完整曲线 | 无全曲线排程 | 必须补最终验收 | E增加.40/.55/.65/.70/1.00（连原.50/.60/.75）；四组合P先.60/.85/1.25，最佳+B00补.65/.72/.75/1/1.50；原§2.3优胜P还含.50 |
| §8.3 局部推理重校准 | 无 | 剩余时间条件 | ws或wc择一小网格；dtau±.025需漂移证据，A3复核一个；同时保锁定旧调度曲线，分离训练和重调旋钮收益 |
| §8.3 最终matched-C与CI | 现queue仅同臂跨knob CI | **当前不是候选−基线CI，遗漏** | C=.78/.72/.61/.50只在共同括区，150源paired bootstrap2000；Cross/Same/All/逐派/wrong-target，选择后CI不称独立盲测 |

## 10. 当前执行器的关键偏差（补全runner需消除）

1. **没有selection锁定。** 顶层config的`p_swd_policy/p_swd_jacobian_power/p_y_mode/e_texture_target/e_pixel_cap_ratio`并不自动成为后段基座：`_run_p_arm/_run_e_arm`按各arm字段/default读取。P LR臂hardcode stratified+p.5，P Burn0/Beta落first6+p0；E后段落rec/interpolated/cap0。不能宣称优化器在“已选修正版”上公平比较。
2. **不同N与不同beta。** J1=500而F3/J0=600；P beta=.5不是原P-O4/O5/O6；E beta=0不是E-O3/O4；E1e-4/500不是方案优先6e-5/500，而是本应条件300步上界。先导可保留为额外探索，但不能改名抵账。
3. **F6b-S阻塞理由混入独立H项。** S行原Haar不变；Haar未实现只能阻塞H/SH，不应自动阻塞S。应以真实端点/mode/逐样本feature loss和gradient parity门禁决定S。新Haar helper即使后来添加也不能追认旧队列已测。
4. **保存不等于验收。** online/EMA/SWA已写文件，`evaluate_p/e`默认只读EMA；必须补同N相同轨迹正式质量比较。Muon有optim/calibration helper但主arm implemented=false；R6 extend/joint_eval同样没有注册执行器。
5. **仅全局墙钟，不是阶段研究预算。** 静态列表没有R4/R5各3h探索保底和提前完成补项逻辑；较短先导列表早跑完不等于可结束研究。新的continuation应保持同一累计deadline，不新开16h重置预算，不重复启动同GPU训练。
6. **诊断日志缺失不能替代为“无异常”。** 真实teacher deficit、raw域差、cap activation、τ/类别曝光、group RMS与早期脉冲需要实际采集；无文件/未实现应标未完成，不写成科学排除。

## 11. 最低补全顺序与允许省略边界

按原§9.2执行，不要求全笛卡尔积：

1. 核对/保存R1与R2/R3选择、原模型对照和真实诊断；保住P-J1同N控制、E-F6b-S与一个独立中段权重对照。raw100/pixel8/coarse noise/LCN可按原优先级推后，raw50/cap按真实诊断省略。
2. P/E各完成两侧LR、匹配Burn0、至少一个有依据的**原方案beta**。补在线/EMA/SWA至少各核最优两条轨迹；借已有checkpoint复用，但不能把不同recipe/更新数当控制。
3. 至少一核完成真实目标shadow标定后的AdamW–Mu-Rel1公平对照；另一核若成本/工程门禁不能完成须明确“未跑”。Mu-Std优先扩展；参数组G1有明确预算位置，不应因help函数存在而打勾。
4. 有剩余阶段预算按原顺序补高价值候选/加深；R6至少完成实际B00/B10/B01/B11与最终工作点，不把条件自举教师可取消扩大为整个R6可取消。
5. 全部正式结果保存：`R4_REPORT.md`、每臂Cross/Same/All/逐任务表、`grad_diagnostics.jsonl`、`best_recipe_E/P`与`best_inference`、权重类型/resume/hash、1–3个基于真实趋势的NEXT；无胜者写`retain_original`，未跑不写失败。**调参完成前不生成中间图。**

科学上可省略：membership无法复原后的同bank A3、无raw映射/无强域差后的raw候选、cap不binding后的cap扩展、无teacher能量缺口后的重心优先级降低、无新teacher上限后的全池自举、无欠更新后的高LR/Rel2、无条件响应问题后的G3。每项都必须有诊断/资产证据及原章节理由。工程上未实现的核心实验则是待补/阻塞，不能伪装成原方案许可的省略。
