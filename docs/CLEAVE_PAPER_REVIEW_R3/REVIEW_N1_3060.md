# N1｜3060 独立视觉评测与效率补测

更新时间：2026-11-30。4090 本阶段仅做调参；本实验在冻结工作点和已完成图像上执行。N1 不新增 F1 风格转换模型图，不续用旧 27B F2 判决，也不以 VLM 结论替代客观评分。N0 是启动正式请求的质量门；若不通过，停止该配置并保留报告。用户原计划允许8B主选、7B备选，二者各自独立校准；不得修改阈值、按正式胜负选择裁判或混合投票。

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
| N1-H | HI1 | F1 One按最近完整F1内容档位（当前tau=.65）vs SG | 与HC1相同60题及同reference hash | 120 | 留出域同参考实例验证 |
| **合计** |  | **7×60** |  | **840** | 不包括N0和最多2次的预注册失败重试 |

抽样不查看模型视觉分、VLM胜负或失败程度。C轨首40项是20组合各取2题，余20为同组合第三题。H轨先从38画家各选1源，再按未达目标数做内容哈希补足22源；完整source ID在manifest冻结。N0使用12个独立F1源，已从artist-balanced190名单排除。每项每个task pair对同一图组以A/B与B/A各请求一次，顺序随机；图像文件名和prompt中没有方法名。

## 2. N0裁判有效性

N0共12 pair、24次双位置请求：4相同候选预期overall tie；4正确/错目标参考输出，检查style winner；4 intact/固定4×4无损tile置换结构损坏输出，检查content winner。每一种均双位置。输入来自既有F1 s=1.00正确/错参考图，结构损坏仅由已存在RGB进行确定性tile permutation，不生成模型图。

预注册基本门：有效JSON≥95%，且首轮请求有效JSON也必须≥95%（固定分母24，网络/解析失败保留，不能靠重试消掉）；相同图overall tie≥75%；正确目标style选择≥75%；结构损坏对content winner≥75%；overall位置一致≥75%；decisive总体A/B位置偏差≤25个百分点。记录原始响应、端到端耗时、独立HTTP耗时、失败与200ms采样的启动/N0/正式阶段显存峰值。门失败则该配置不启动840次正式盲评。只使用原计划的8B/7B有限候选，全部控制失败公开保留，不按正式偏好挑选裁判或放宽门槛。

## 3. 模型部署、盲法与响应记录

首选官方Qwen3-VL-8B-Instruct-GGUF **Q4_K_M + F16 vision projector**。固定模型revision/文件SHA、llama.cpp与llama-server binary SHA、单请求串行、Q4权重全部驻GPU优先、F16 vision、ctx 8192、temperature=0、seed 20261130、max output 384、图像512²，限制keep-alive/batch并在N0实际测量。8B模型与FP16 vision文件合计约6.19GB，不把文件大小当显存峰值。需有12GB实测余量；若内存不足，先调低KV/context上限并对24调用完整重标定，不启用27B CPU offload。

N1响应只写入独立 `runs/paper_evidence_r3/n1_3060/`：冻结input/runtime/protocol hashes、N0校准、`formal_pairs.jsonl`、逐调用`formal_attempts.jsonl`、实时progress、source/artist统计和最终summary。失败最多重试2次；每次原始请求/响应与error均append并fsync。协议hash变化必须用新版本目录，不在部分既有投票上偷偷切模型。旧F2 27B票只留历史探索，不合并。

## 4. 统计、盲审与效率

同一pair的A/B与B/A先分别映射到候选A/B，再取平均；TIE=.5。每个comparison分轴报告有效pair数、胜率及4,000次source-cluster bootstrap CI；列双位置一致率、翻转率、tie比例。H对同时报告artist-cluster CI及artist-macro。若结果无效/单位置不完整则登记，不能将两次位置判断视作独立样本数。

固定60题不因输出可用性而重选。当前Seedream在4个已冻结任务的原始图像不存在，已按精确task ID、角色与相对路径登记：索引68、74、474、681（完整ID见代码窄白名单和`external_rgb_applied.json`）。这4对保留在420对/840调用的计划分母中，两位置明确登记“未请求/原始RGB缺失”，不进入API重试、不换图或换题。其余素材全部严格通过后可执行最多832次；若4题仍缺，最终总报告必须是partial，VC4分母56/60，其余6组仍各60。白名单之外任何缺失、hash变化或未冻结工作点仍阻止启动。

同一F1队列中的StyleGallery现有750运行提供正式GPU忙时吞吐；完成后可只对已存S3的E/P速度JSON作归档，不重新测。明确新增的GPU效率门是V36 One tau=.50 RGB→RGB B1/B4，鲜reference re-encode与固定reference cache分别报告，含模型初始化、cache构造、first call、steady-state P50/P95及NFE；不是质量评测，也不与latent cache冒充用户RGB路径。

## 5. 3060状态与剩余阻塞

按 **11:49** 实测快照，F115臂统一评分、30组配对与最终报告全部完成，报告`complete/missing_gates=[]`。五组开发候选各60/60恢复；H实际冻结工作点为P=.85（DINO-C .70710 vs SG .69938）及One tau=.65（.72543）。judge_v2于11:26:52完成24次N0，**拒绝**：首轮JSON有效率100%，相同图判平0%，正确目标50%，结构控制12.5%，位置一致0%，24次overall全部选Y。相同控制的实际候选PNG哈希确实相同。旧票与拒绝报告[单独保留](evidence/n0_qwen3_v2_rejected.json)，正式请求为0，不能写成N1完成。

V36四配置真实RGB测速已完成并回收，见[数据](evidence/v36_rgb_efficiency.json)。官方Q4/F16的远端SHA通过；CUDA runtime压缩包原已存在，现已校验并解包。隔离loader启动须以llama二进制目录为cwd，并将实际CUDA runtime目录和`/usr/lib/wsl/lib`放入library path；设备枚举已识别CUDA0与12GB显存。首轮无后端启动的旧协议与日志保留，新协议尝试放在`n1_3060/judge_v2`。候选图仍引用原保存路径，不复制大图或重生成。

独立视觉传输诊断共4次，红/蓝单图和双图顺序交换均正确，未计入N0或正式结果。llama启动日志明确提示Qwen-VL视觉定位应至少使用1024图像token。新`judge_v3`保持模型、原图512²、样本、评价rubric和门槛，改为每张图前显式标注角色、关闭跨请求prompt缓存，并设`--image-min-tokens 1024`；这可能增加编码token及显存，须以新N0实测验收，不能预先归因旧失败或宣称已修复质量。每个新配置单独冻结协议，旧票不复用。

11:49的主worker PID3822、N0/N1子进程PID3834曾在tmux `cleave-r3-vlm-longrun`中启动；11:54:04完成24次N0并拒绝，随后正常退出。新配置相同图判平100%，正确目标62.5%，结构控制0%，overall位置一致41.67%，位置偏差43.75pp；显存峰值8024MiB，平均8.737s/请求。完整[拒绝记录](evidence/n0_qwen3_v3_rejected.json)单独保留。改正传输后能认出相同图，仍不能充当可靠的正式裁判。

`exp.paper_evidence.n1_longrun`直接复用已恢复素材，不重启生成/测速。同一协议成功票逐条fsync，重启按request key跳过；请求最多3次尝试；进程故障最多2次自动恢复，每次等待30s。N0拒绝立即结束，不通过重复校准洗掉失败。通过门后自动完成正式盲评、source/artist统计、固定例图和报告导出。代码和资产均本地准备、提交Git并按提交字节同步3060回读SHA。固定样例只取每组预冻结前2题，不按胜负挑图。

Windows计划任务`WEAVE-3060-WSL-Keepalive`以`sleep infinity`保持WSL生命周期，实验进程仍在tmux。Unix socket必须放Linux文件系统，路径为`/run/weave-tmux-0/r3-n1.sock`；代码与热数据继续在`/mnt/i/Latent_Style/WEAVE`。09:59恢复前曾观察WSL退出、SG评分停在684/750；恢复按已有行继续到750，无需重生成。

查看会话：

```powershell
ssh 3060 "wsl.exe -d Ubuntu-22.04 -- tmux -S /run/weave-tmux-0/r3-n1.sock attach -t cleave-r3-vlm-fallback"
```

持久队列顺序：复用已完成输入/候选/测速→核验runtime→24次N0→门通过且F1报告通过后正式N1→独立reporter导出。每阶段独立进程、独立日志；恢复失败仍完成可做的其他恢复及测速，随后阻止不完整素材进入裁判。N0拒绝则不启动正式请求，保留响应与显存记录。

当前备选运行目录为`runs/paper_evidence_r3/n1_3060/judge_qwen25`。下载准备看`preparation_status.json`及`fallback.log`，启动裁判后看`followthrough_status.json`、`progress.json`、`worker.log`和`llama_server.log`，结束后报告在`report/`。素材恢复后不再次重建manifest覆盖恢复记录。协议只在全部准备完成后冻结，旧27B结果不混入。完整阵列见[实验矩阵状态](EXPERIMENT_MATRIX_STATUS.md)。

同配置断点恢复（只在会话已结束时调用，不会重复启动已有tmux）：

```powershell
ssh 3060 "wsl.exe -d Ubuntu-22.04 --cd /mnt/i/Latent_Style/WEAVE -- python3 -m exp.paper_evidence.vlm_fallback --prior runs/paper_evidence_r3/n1_3060/judge_v3 --base runs/paper_evidence_r3/n1_3060/judge_qwen25 --launch"
```

## 6. 已授权7B备选的持久接续

使用[LM Studio社区GGUF](https://huggingface.co/lmstudio-community/Qwen2.5-VL-7B-Instruct-GGUF)，不是Qwen官方GGUF。固定revision `2d350a1a14df15a8df7c51f96fb680e566399488`，Q4_K_M为4,683,072,032 bytes、SHA `08b4e59684acb6262e3b127dbaee3bf0d6d29b0f364ac346a18467e9354f9972`；FP16 vision为1,354,162,912 bytes、SHA `c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde`。文件保存于I盘`weights/qwen2.5-vl-7b-instruct-gguf`，不移动到冷盘。

3060直连HF超时；已改用可达的`hf-mirror.com`解析同一固定revision，最终SHA仍按上面HF源记录核验。临时代理转发尝试已关闭，不成为长跑依赖。12:10实测Q4下载约8.4MiB/s并持续推进；tmux `cleave-r3-vlm-fallback`负责两文件断点下载与SHA→独立24次N0→过门后最多832次正式调用→统计/报告，不需要用户手动续接。7B仍须通过同一门槛，不能预先宣称可靠或将8B票带入统计。若备选也拒绝，会保存拒绝原因并结束，保持正式结果为空。
