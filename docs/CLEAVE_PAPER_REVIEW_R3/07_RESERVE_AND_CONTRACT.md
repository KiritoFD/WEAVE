# 07｜机动预算与全局执行合同（R3）

**2026-11-30现行覆盖：** 3060接续F1外部基线、N0/N1独立视觉评价及缺失效率证据；4090只调参。B3容量×起点与C1解码机制已完成，保留负结果；N2-A第二seed、Full Decoder网格、Encoder蒸馏、Full TRT全量验收和共享主干重训均关闭。下面原4090/27B排程与条件性N2-A仅保留历史规范，不构成现行执行授权。现行顺序和现场状态见 [实验阵列](EXPERIMENT_MATRIX_STATUS.md) 与 [N1 3060](REVIEW_N1_3060.md)。

**后续执行覆盖（2026-11-29 23:51 UTC+8）：** 原选择脚本、ordered train IDs、curation、tasks/references及源图已经定向恢复；I/F两套输入按原seed产出同一150源顺序、38画家/29画派、零审计重叠。独立`runs/paper_evidence_r3/f1/rebuilt_v1`的新spec、参考合同及provenance已冻结；12臂×750生成与原生评分完成，统一评分/实例/LPIPS和三外部基线仍在串行推进。旧summary不参与新质量统计。原历史spec字节不可验真仍披露，不能把它误写成当前无可用输入。详见 [S1进展](REVIEW_S1.md)。

**原授权预算为48–72 GPU·h；本轮 3060 S1/S2/S3 队列已结束。** 原排程估算 3060 21–25h（上限26h）+4090 N1 后置9–10h（上限12h），这是预算，不是本轮验证的精确占卡总时长。机动预算不是默认任务包；各机器按真实日志独立核算，CPU 统计不重复计入 GPU 时间。此次仅处理 3060 线，4090/N1 不在任务范围。F1 原始冻结身份合同仍缺，是本轮遗留的明确证据缺口；不因允许机时自动重抽名单。

本轮后续已补三种归档基线2245图评分（固定点总744项、A3 36臂/127配对），及同原650名单的新鲜full-FP32 ConvNeXt/SVD数值对照。F1上游V36 eval-assets cache、I/F curation manifest和原序4400训练ID已找回，已完成确定性选择审计并启动fresh评测；这些资产不等于历史原spec，生成完成亦不等于正式外部比较完成。

## 1. 可开启的机动任务（按价值排序）

| 触发条件 | 行动 | 单次追加上限 | 是否默认 |
|---|---|---:|---|
| S2同参考V36四档任一覆盖不完整 | 同任务 ID 续剩余生成/评分，保持参考 hash 与 750 | 3060 2–6h，按实测缺口 | B2 已 complete，无需追加 |
| 原始 F1 spec/selected records/audit/reference contract 恢复且 SG 权重可用 | 先验证 150 源/38 画家/750 task 合同，然后按原 F1 固定任务执行；未恢复前禁止重抽 | 3060 2–6h，按实测吞吐 | 已基于恢复输入冻结fresh合同；core9000完成，外部750排队 |
| B3 .85/1.00 四格的逐任务行缺失/损坏，或复核发现合同错配 | 只补确实不可恢复的臂；保持 750 与完整四格，不恢复 E-only 中间起点 | 3060 1–4h | 两层四格已完成且行级校验通过 |
| N1完整60题双位置不足 | 先保证每对40题完整层级，再补预注册20题、失败请求 | 4090 2–4h | 必要时补，不能按胜负决定 |
| B3交互是正文主要科学主张，且需要训练seed独立复核；或C0/C2历史合同无法建立 | N2-A：同配方22M/44M第二seed，2×2×2复核（下节） | 4090 8–12h | 需伙伴批准 |
| S3需要某个真正缺失的P9b s100正确/错误端点用于新主张 | 最小D0/S10B端点修复，复用已存latent；无端点则退回已有P9b结论 | 3060 ≤2h | 条件性 |
| 已有同参考F1 750结果而论文仍需域外视觉独立性 | N1-I扩展F1分层40/60题双位置；独立统计 | 4090 2–4h | 条件性 |

机动按真实吞吐和论文主张选择，不要求累计烧满预算。B3 s=.85 交互主检验未支持交互；不因 CI 跨零而刷样本、挑强度或追加 seed。**删除**：共享主干重训 N2-B、完整照片扩展 D2-P、Encoder b=.5、Decoder α=.5全量网格、Full TRT 重门控、再次扫 LR/Muon、V38 生产训练、更多基线凑数量。额外的视觉/N1 工作需单独排在 4090 线，不属于此次 3060 任务。

## 2. N2-A：条件性容量×草稿复核（不是生产训练）

仅当B3作为主文机制的证据确实需要新seed，且同配方历史第二seed不可复用时，审批后在4090执行。若主张只保留“现有容量和草稿的两个受控作用”，可完全取消N2-A。先核查所有正式权重和训练合同、数据划分/Pool C/Q32/Y16/loss/LR/EMA/有效batch/3500步、width与cond_dim，复用Stage C训练入口。禁止把只训好一个容量与旧seed另一容量拼成对照。

| 阶段 | 内容 | ETA |
|---|---|---:|
| N2A0 | 第二seed、相同训练合同、100step可行性及速度 | 0.5–1h |
| N2A1 | C0 22M、C2 44M，各3500步，同训练曝光和新seed | 2–3h |
| N2A2 | 2容量×raw/E+A3×s=.85/1.00，共8臂×750（复用同合同raw/latent） | 3–5h |
| N2A3 | 两seed交互效应、源簇CI、必要的独立诊断 | 1–2h |
| N2A4 | 归档，更新正文主张 | 0.5–1h |

总预计8–12h，历史训练时间只作参考。两个容量的优化器更新数/数据/噪声、初始化规则、decoder及P8最终推理调度保持一致；不按test750选模型或提前停一组。分别报告seed1与seed2差中差及源簇CI；两seed不是训练随机性总体的充分统计样本。不因seed2效果差删除。既有V35/V36不替换。若历史合同根本无法建立，先明确该对照是新的matched pair而非真正复现；伙伴可以决定停止而保留已有实证主张。

## 3. 全局执行与数据合同

F1 恢复后的入口已准备：`python -m exp.paper_evidence.f1_reference_contract --dry-run` 只核验原 frozen spec/audit、V36 `refs150.records` 顺序、原始 RGB 与哈希；校验完成后才能写 SG manifest。`python -m exp.paper_evidence.lpips_repair --dry-run` 核验原始像素/raw/eval；`python -m exp.paper_evidence.f1_statistics --help` 提供显式候选/基线评分统计参数。V36 cache已恢复，fresh spec/audit与原参考合同已冻结在rebuilt_v1；旧artifact路径只读，不冒称历史spec已恢复。LPIPS只写versioned eval与provenance；artist bootstrap的簇数是实际38位画家，不能当成150个独立画家。

代码已在本地按 R3 文件提交。使用 `python -m exp.paper_evidence.sync_3060 --revision <commit>` 可把该提交中经白名单检查的 R3 文档、统计/恢复代码、证据和测试同步到既有 `I:\Latent_Style\WEAVE`，逐文件回读 SHA 并写本地同步回执；该入口不传输权重/cache，也不启动 GPU。

建议统一 `runs/paper_evidence_r3/{s1,s2,s3,n1,reserve}/`，旧 runs 只读。已完成 S1/S2/S3 实际产物可原路径复用，已在结果报告登记任务合同和 SHA；**不得因目录名变更重新运行**。每臂保存 `manifest.json/config.json/hashes.json`、raw 或可核验旧 raw 链接、`per_task.jsonl`/`eval.json`、`summary.json/paired_ci.json/coverage.json`、`progress.json/attempts.jsonl/timing.jsonl`。字段至少 dataset/scope、task_id、original_task_index、source/artist/target ID、ref ID 与原始 hash、arm、weight/config/seed/noise/evaluator/preprocess/output hash、是否真实 reuse。不能从聚合均值模拟逐任务结果。

### 3.1 运行与恢复

- GPU独占worker；实际空卡、资产齐备后计时，不kill其他项目。CPU分析并行但限制I/O与线程。不同阶段独立进程释放CUDA上下文。
- WSL/Linux tmux，Windows持久计划任务需核对真实进程、日志、退出码与工作目录；断开SSH/RDP后检查持续推进。不要用PID、DONE或计划文件当完成证据。
- 固定manifest顺序/哈希；同参考的原始task_index不可因子集重新编号。SG缓存键含真实图像内容/预处理/配置，不以同路径推定同内容。重试至多2次，OOM降batch而不改分辨率、求解步数/模型或评价。失败隔离继续，最终报告覆盖及失败，禁止替换输出补数。
- 每片最后30–60min留评分/保存，deadline到点停止新长任务，保留已完成组。每分钟原子更新最后有效输出时间、成功/失败数、当前arm、实际sec/img、显存/功率/温度、ETA；超时先诊断再恢复。大型图像留节点，仅白名单scp轻量报告和必要定性图，校验hash。
- 最小门禁：任务 join 唯一/750 全覆盖、Cross/Same 标签与 source cluster 映射、ref hash 与实际输入、LPIPS Identity、source-cluster CI 重复权重、跨核插值禁止、严格非劣门。已在 `finalize_r3.py` 对结果封板实现并验证任务 split 篡改拒绝、B3 四格 summary/rows、E/P 部署门和速度合同；功能 smoke 不计质量样本。

### 3.2 统计与评价合同

- test750=Cross600+Same150，All750仅完整同权重时为.8/.2；F1 750全跨、150源/38画家独立数据域，不套此公式。主图Cross600，Same150单列真实C/LPIPS/Top，All750补充。
- 当前本地 `runs/paper_audit/f1_summary.json` 不能单独满足 F1 合同：其源码汇总在全部 750 task 上按 source cluster bootstrap，且没有原 task rows/source artist/reference mapping；不得称为 38-artist bootstrap 或本轮复核。V36 cache、两份 curation manifest、I侧tasks/references及原序V18训练ID已按定向路径恢复；新的fresh spec/selected records/audit及参考合同已经冻结；只用完整新逐任务行补算artist-cluster/macro和外部paired CI。
- 各外部方法共同有效task集合逐对计算，缺项披露（StyleShot745/Seedream720等）。固定工作点与匹配内容分开，按source簇2000–4000次bootstrap，重复簇保留重复权重；F1另artist簇CI与artist-macro，不挑最有利CI。
- **等C禁止跨核/跨参考合同/跨起点/跨容量插值。** 各分支沿锁定旋钮序列搜索真实相邻括区；不按C排序来制造跨非相邻旋钮连接。每次draw重算baseline C和各点指标，统一插值系数；多交点按事先规则报告，禁止外推、夹端点、拼最佳S与Top。记录有效draw数和比例；主推断建议≥95%有效。
- 实例主指标Inst-CSD、Inst-DINO-S必须与每任务实际指定原始参考计算，另报C/LPIPS与Bank-S/CSD Top-1，不称特征余弦为纯笔触真值。Class montage与实例ref分轨；类级montage预先从输入参考排除后的原始作品集合选取，不用生成图或S10解码图。VLM双位置先按题合并，再源簇bootstrap，TIE=.5；自动裁判不是人评。
- 多主要检验按预注册指标/方向（必要时Holm），非劣按95%CI边界不按均值；交互四格联合重采样，不以跨seed图像bootstrap宣称训练随机性总体显著。负结果与不确定必须保留。

## 4. 论文与数据封板

统一 `paper_results_r3.json` 每个读数有 dataset/scope、method/profile、weight SHA、ref contract、workpoint、NFE/真实网络调用、evaluator、coverage、原始/CI路径、硬件/计时边界、acceptance。宏/图/表自动读取；旧V32数字、无效F1/F6 LPIPS、旧F2和未验收速度标明历史/探索，不偷偷覆盖。6页正文只保留：Stage-Asymmetric Information Control、V35闭集三贡献、关键完整基准、最强析因/P9b/enc20、F1与半栏One-shot、真实效率；补充材料保留原始结果。修正Prop1满秩及NS近似、Prop2取消错误dropout/Pseudo-Huber推导、参数与NFE、无缝切换撤下，Real-Time按实际路径定义。完整LaTeX编译及官方页数要求另核实。

每片交 `REVIEW_<slice>.md`：真实机时、已完成臂/缺项、负结果、可支持与不可支持的论文句子、原始文件、剩余计划。**达到证据门立即收尾，不必用完48/72h；若缺口仍有明确论文价值，可在允许预算内继续，不强迫压缩到固定5.5h。**
