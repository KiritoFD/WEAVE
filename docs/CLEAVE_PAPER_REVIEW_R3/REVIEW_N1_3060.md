# N1｜3060 独立视觉评测与效率补测

更新时间：2026-11-30。4090 本阶段仅做调参；本实验在冻结工作点和已完成图像上执行。N1 不新增 F1 风格转换模型图，不续用旧 27B F2 判决，也不以 VLM 结论替代客观评分。N0 是启动正式请求的质量门；若不通过，停止并保留报告，不换 prompt/model 来获得想要的结果。

**结果更新（2026-11-30）：** 用户随后明确要求直接运行完整盲评，跳过N0拒绝对该次运行的阻断。本次按原冻结任务和双位置协议完成832/840可请求调用；4个预登记Seedream缺图任务保留在分母中。结果显示832次中831次overall为TIE；N0的目标画法和结构控制正确率均为0%。因此这是已执行的探索性评审，未提供可用于比较方法优劣的判别性证据。原N0拒绝及正式原始票均保留。

## 1. 正式调用矩阵

7 个预先冻结的比较，每项 60 个 task-pair，双位置共 **840 次正式请求**。另有12个不与正式样本重叠的N0控制pair，共24次调用。F1留出中的两项比较另有38 artist/source clustered推断。训练数据隔离声明限于本矩阵冻结的F1 artist-disjoint输入与现有file hashes，不把原历史F1 spec字节无法复原的问题藏起来。

| Stage | ID | 比较 | 60 task-pair抽样 | 正式调用 | 主目的 |
|---|---|---|---|---:|---|
| N1-C | VC1 | E λ=.75 vs Qwen-Image-2.1-Turbo | tasks_750的20个有序Cross组合各3个；源图簇hash排序 | 120 | 单步编辑质量 |
| N1-C | VC2 | P分支最近SG内容C的已测档位 vs StyleGallery | 相同Cross抽样 | 120 | 画派识别优势的视觉代价 |
| N1-C | VC3 | P s=1.25 vs StyleShot | 相同Cross抽样 | 120 | 强编辑下内容保持与风格 |
| N1-C | VC4 | P s=.72 vs Seedream | 相同Cross抽样 | 120 | 重绘与保真的视觉权衡 |
| N1-I | VI1 | S2同参考V36最近SG内容C档位 vs StyleGallery | 同Cross抽样；实际SG原始参考合同完全一致 | 120 | 开放域实例保真。原结果仍是V36低于SG的负结果，VLM不用于替换/否认它 |
| N1-H | HC1 | F1闭集P/E单个真实工作点 vs SG | 晚冻结artist-balanced190中，5目标各12题；38 artist；剔除N0源，固定哈希 | 120 | 未见源画家上的闭集视觉验证 |
| N1-H | HI1 | F1 One tau=.50 vs SG | 与HC1相同60题及同reference hash | 120 | 留出域同参考实例验证 |
| **合计** |  | **7×60** |  | **840** | 不包括N0和最多2次的预注册失败重试 |

抽样不查看模型视觉分、VLM胜负或失败程度。C轨首40项是20组合各取2题，余20为同组合第三题。H轨先从38画家各选1源，再按未达目标数做内容哈希补足22源；完整source ID在manifest冻结。N0使用12个独立F1源，已从artist-balanced190名单排除。每项每个task pair对同一图组以A/B与B/A各请求一次，顺序随机；图像文件名和prompt中没有方法名。

## 2. N0裁判有效性

N0共12 pair、24次双位置请求：4相同候选预期overall tie；4正确/错目标参考输出，检查style winner；4 intact/固定4×4无损tile置换结构损坏输出，检查content winner。每一种均双位置。输入来自既有F1 s=1.00正确/错参考图，结构损坏仅由已存在RGB进行确定性tile permutation，不生成模型图。

预注册基本门：有效JSON≥95%，且首轮请求有效JSON也必须≥95%（固定分母24，网络/解析失败保留，不能靠重试消掉）；相同图overall tie≥75%；正确目标style选择≥75%；结构损坏对content winner≥75%；overall位置一致≥75%；decisive总体A/B位置偏差≤25个百分点。记录原始响应、端到端耗时、独立HTTP耗时、失败与200ms采样的启动/N0/正式阶段显存峰值。门失败则不启动840次正式盲评；不得改问题措辞、小模型、阈值后挑选通过。

## 3. 模型部署、盲法与响应记录

首选官方Qwen3-VL-8B-Instruct-GGUF **Q4_K_M + F16 vision projector**。固定模型revision/文件SHA、llama.cpp与llama-server binary SHA、单请求串行、Q4权重全部驻GPU优先、F16 vision、ctx 8192、temperature=0、seed 20261130、max output 384、图像512²，限制keep-alive/batch并在N0实际测量。8B模型与FP16 vision文件合计约6.19GB，不把文件大小当显存峰值。需有12GB实测余量；若内存不足，先调低KV/context上限并对24调用完整重标定，不启用27B CPU offload。

N1响应只写入独立 `runs/paper_evidence_r3/n1_3060/`：冻结input/runtime/protocol hashes、N0校准、`formal_pairs.jsonl`、逐调用`formal_attempts.jsonl`、实时progress、source/artist统计和最终summary。失败最多重试2次；每次原始请求/响应与error均append并fsync。协议hash变化必须用新版本目录，不在部分既有投票上偷偷切模型。旧F2 27B票只留历史探索，不合并。

## 4. 统计、盲审与效率

同一pair的A/B与B/A先分别映射到候选A/B，再取平均；TIE=.5。每个comparison分轴报告有效pair数、胜率及4,000次source-cluster bootstrap CI；列双位置一致率、翻转率、tie比例。H对同时报告artist-cluster CI及artist-macro。若结果无效/单位置不完整则登记，不能将两次位置判断视作独立样本数。

固定60题不因输出可用性而重选。当前Seedream在4个已冻结任务的原始图像不存在，已按精确task ID、角色与相对路径登记：索引68、74、474、681（完整ID见代码窄白名单和`external_rgb_applied.json`）。这4对保留在420对/840调用的计划分母中，两位置明确登记“未请求/原始RGB缺失”，不进入API重试、不换图或换题。其余素材全部严格通过后可执行最多832次；若4题仍缺，最终总报告必须是partial，VC4分母56/60，其余6组仍各60。白名单之外任何缺失、hash变化或未冻结工作点仍阻止启动。

同一F1队列中的StyleGallery现有750运行提供正式GPU忙时吞吐；完成后可只对已存S3的E/P速度JSON作归档，不重新测。明确新增的GPU效率门是V36 One tau=.50 RGB→RGB B1/B4，鲜reference re-encode与固定reference cache分别报告，含模型初始化、cache构造、first call、steady-state P50/P95及NFE；不是质量评测，也不与latent cache冒充用户RGB路径。

## 5. 3060状态与剩余阻塞

按 **10:25** 实测快照，F1三种外部基线全部750生成与统一评分完成；30组CPU配对已有19组完成，第20组运行。原F1 followthrough/report两条tmux保持存活。

官方Q4和F16视觉权重下载与SHA均通过，正在传入3060 I盘。N0 revision2共48个角色SHA已验证；Qwen60、Seedream56原图已同步。开发集VC1/VC4/VI1可从既有完整RGB导出，VC2使用原P.85 latent仅S10解码，VC3按原P8固定噪声/750索引/ema/schedule定向重算60题。此为素材恢复，不新增扫参或F1生成。

10:24:51持久队列已启动，PID1451正在CPU准备输入：`cleave-r3-n1-followthrough`。代码提交`491f797`、socket修复`7de1604`已按Git字节同步回读。5项协议测试在本地及3060均通过；P.85 latent的SHA、750 IDs和tensor形状已本地核实。启动后的实际GPU恢复和N0还需以各stage日志验收，不能把测试当正式结果。

Windows计划任务`WEAVE-3060-WSL-Keepalive`以`sleep infinity`保持WSL生命周期，实验进程仍在tmux。Unix socket必须放Linux文件系统，路径为`/run/weave-tmux-0/r3-n1.sock`；代码与热数据继续在`/mnt/i/Latent_Style/WEAVE`。09:59恢复前曾观察WSL退出、SG评分停在684/750；恢复按已有行继续到750，无需重生成。

查看会话：

```powershell
ssh 3060 "wsl.exe -d Ubuntu-22.04 -- tmux -S /run/weave-tmux-0/r3-n1.sock attach -t cleave-r3-n1-followthrough"
```

持久队列按当时冻结时设计为：固定输入CPU构造→候选恢复→等待F1统计及报告→V36 RGB测速→N0→正式N1。运行期间用户指令更新为不等待N0通过，随后单独目录完成完整盲评。本次没有修改N0记录，也没有将其校准结果混入正式图像响应。

状态入口为`runs/paper_evidence_r3/n1_3060/followthrough_status.json`，日志在同目录`followthrough.log`与`logs/`。完整阵列见[实验矩阵状态](EXPERIMENT_MATRIX_STATUS.md)。

## 7. 全量盲评结果

用户明确要求完整运行后，`blind_qwen25_full`于2026-11-30完成 **832/840** 个请求。7组中的6组各完成60/60双位置task-pair；VC4完成56/60，差额是4个已预登记、没有Seedream原图的任务，共8个未请求位置。没有补题或替换图像。

| 比较 | 双位置题 | overall A偏好（TIE=.5） | source cluster CI95 | TIE调用率 |
|---|---:|---:|---:|---:|
| VC1 E λ=.75 vs Qwen-Image-Turbo | 60/60 | .500 | [.500,.500] | 100% |
| VC2 P最近等内容档 vs StyleGallery | 60/60 | .500 | [.500,.500] | 100% |
| VC3 P s=1.25 vs StyleShot | 60/60 | .500 | [.500,.500] | 100% |
| VC4 P s=.72 vs Seedream | 56/60 | .500 | [.500,.500] | 100% |
| VI1 V36同参考 vs StyleGallery | 60/60 | .496 | [.488,.500] | 99.2% |
| HC1 Holdout闭集 vs StyleGallery | 60/60 | .500 | [.500,.500] | 100% |
| HI1 Holdout One-shot vs StyleGallery | 60/60 | .500 | [.500,.500] | 100% |

原始832条回答中，`overall/style/content/repainting/cleanliness/leakage`六轴的平局数分别为 **831/831/832/831/831/832**。唯一非平局是VI1的一个位置；反向位置仍为平局。其他比较的两位置回答全部平局。胜率接近0.5主要是因为把TIE按0.5计分，不能解释为双方质量相等。结合此前N0的目标画法和结构控制均为0%，本次盲评没有形成有判别力的胜负证据，只显示模型能返回格式有效的回答。

完整机器结果见工作区副本：`runs/paper_evidence_r3/n1_3060/n1_summary.json`、`formal_pairs.jsonl`、`blind_protocol.json`、`N1_REPORT.md`及`n1_paper_export.json`。3060保留全量原始attempts、图像、协议和图表于`runs/paper_evidence_r3/n1_3060/blind_qwen25_full/`。协议hash：`dd13f4894a0131ef0b044b4ec495c059d040b933eb5083d0f0a4ca925c4331d6`。本次越过N0的授权写入协议和summary边界字段；原N0拒绝记录保持独立。

## 8. 单候选10分制评分（重新运行）

针对上一轮A/B回答831/832为TIE，按用户要求改为每次只显示三张图：内容源图、风格参考图、一个候选输出。模型分别给**风格忠实度**与**内容保持度**打1–10整数分，两个轴独立判断；提示词不再出现TIE或候选对比字段。每个candidate image单独请求，因此冻结420题中可用的836张候选图会各得到一组双维评分。

量表在提示词中固定：风格1=看不出风格迁移，5=混合/部分风格特征，10=与参考画法高度一致；内容1=源场景大部分丢失，5=仍可认出但有明显改动，10=源图物体、数量、几何与布局均保留。返回必须恰为`style_score`、`content_score`两个1–10整数和简短理由，拒绝布尔、小数、越界与A/B/TIE字段。

新队列为`cleave-r3-vlm-score10`，目录`runs/paper_evidence_r3/n1_3060/score10_probe`，旧832条A/B逐位置票没有覆盖或混入。20:09启动；20:11实测10/836张有效评分，GPU约7350MiB。队列会对每张图写入并fsync结果、按request key恢复，完成后输出每组每候选及按目标画派分层的均值、中位数、标准差和source-cluster 95%区间。既往N0已拒绝，因此这些分数是用户要求的探索性直接评分，不称校准验证后的主观评测证据。

查看进度：

```powershell
ssh 3060 "wsl.exe -d Ubuntu-22.04 --cd /mnt/i/Latent_Style/WEAVE -- cat runs/paper_evidence_r3/n1_3060/score10_probe/score10_progress.json"
ssh 3060 "wsl.exe -d Ubuntu-22.04 -- tmux -S /run/weave-tmux-0/r3-n1.sock attach -t cleave-r3-vlm-score10"
```

实现位于`exp/paper_evidence/n1_score10.py`；`tests/test_n1_vlm.py`含严格整数格式、范围和拒绝pairwise字段检查，13项测试通过。完成报告为`score10_probe/SCORE10_REPORT.md`，逐候选明细为`score10_ratings.jsonl`。

最终状态：`complete`，836/836评分，JSON解析失败及重试均为0。全局风格分均值6.201/10、中位数7；内容分均值4.726/10、中位数3。各组汇总：

| 比较 | A 张数 | A 风格 | A 内容 | B 张数 | B 风格 | B 内容 |
|---|---:|---:|---:|---:|---:|---:|
| VC1 | 60 | 5.88 | 4.25 | 60 | 6.83 | 7.52 |
| VC2 | 60 | 5.70 | 3.83 | 60 | 5.97 | 4.77 |
| VC3 | 60 | 5.62 | 2.20 | 60 | 7.40 | 4.48 |
| VC4 | 60 | 6.23 | 4.38 | 56 | 7.54 | 7.27 |
| VI1 | 60 | 5.37 | 3.90 | 60 | 5.87 | 4.83 |
| HC1 | 60 | 6.47 | 4.85 | 60 | 6.45 | 5.07 |
| HI1 | 60 | 5.72 | 4.10 | 60 | 5.87 | 4.88 |

每个均值的source-cluster CI95、目标画派分层统计和完整元数据见`runs/paper_evidence_r3/n1_3060/score10_probe/score10_summary.json`及`SCORE10_REPORT.md`。原N0拒绝意味着这些都是未校准VLM给出的探索性分数，不应替代客观指标或人工评价。原始836条分数完整保留；汇总器曾首次遇到bootstrap参数名错误，随后仅用已保存分数完成纯CPU重算。最终汇总按`(comparison, task_id, candidate)`隔离，避免不同比较重用task ID时串组；未重新请求模型。
