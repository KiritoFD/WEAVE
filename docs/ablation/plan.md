# CLEAVE 部件与训练消融计划

运行边界更新（2026-12-08 00:38）：用户重新授权4090并要求缩小batch，覆盖23:09让卡禁令。4090留至少4GiB空闲，山水与DiT两个推理服务不得发信号、重启或修改；3060继续串行评分。小batch完整三seed队列已在独立冻结release启动，详情见[进度](progress.md)及[训练合同](training_contract.md)。

更新日期：2026-12-08（Asia/Shanghai）。A执行设备为RTX 3060 12GB；4090负责后续训练，各卡内部串行。运行事实见[进度](progress.md)，已核结论见[消融报告](conclusions.md)。

## 研究问题与范围

CLEAVE通过结构条件过滤、E→A3→P轨迹和S10B解码共同控制内容与风格。消融要回答：各阶段改变了哪些信息？收益是否来自内容损失、目标类别偏置或训练随机性？在相同内容水平和训练预算下，哪些设计仍有收益？

本目标包含 **A1–A5冻结权重干预、B1–B4损失与数据训练对照、C1–C4架构与解码器研究，以及核心臂seed 42/43/44复验**。A的177臂已验收；原配对E大batch队列10/21已训练并保留，其seed42的B1/B2共70个工作点已在3060完成并回收验收。新三seed E21统一batch32/micro32/pixel4、2800更新，完成后自动接续P12统一batch64/micro16、3500更新；更新数、学习率、EMA、BF16保持各自原规则。有效batch变化改变样本曝光及随机序列，因此新旧合同分列，新三seed全部按同一小batch合同训练，不用旧权重补齐新矩阵；seed42新B1→B2共70工作点已在3060独立tmux串行启动。首400步计时及首臂总成本用于评估吞吐，不把曝光减少直接当作整体加速。C和多seed质量评分仍未完成。历史V35的25臂不是新矩阵的完成证明；原scratch四格顶层seed42未贯通实际RNG，不计三seed验收。

## 共同实验合同

| 项目 | 固定内容及报告要求 |
|---|---|
| 数据 | 同序Test750：150源图×5目标画派；Cross600为主结果，Same150正常经过模型、独立报告。记录task-id、源图、目标标签与资产哈希。 |
| 生成与解码 | 冻结E/P/A0、A3、K8、Q32和S10B；项目scaled latent经`decode_s10`除以.18215，checkpoint内PQC恰好应用一次。C1 decoder swap明确作为例外。 |
| 随机性 | 同任务共享epsilon；推理随机路由固定seed=20261206并保存映射。推理seed、bootstrap seed、训练seed分别记录。 |
| 工作点 | 同强度结果与等DINO-C结果同时报告。正式P名义六步含首步中点修正：7次批量P调用，四分支等价28次单条件评估。组合干预不自动代表实际计算量减少。 |
| 指标 | Cross600的DINO-C/S、CSD Top-1、LPIPS，以及CLIP、Margin、Affinity、分画派指标和Same150；裁判版本及分母明文列出。当前CLIP裁判为ViT-B/32。 |
| 统计 | 150源图簇配对bootstrap，2000次。每次等内容重采样重新计算曲线和插值；只在共同实测覆盖且曲线满足约束时报告，记录有效次数，不外推、不钳制端点。 |
| 训练 | 同seed内共享生成器step0、优化器规则、数据顺序、噪声流、有效batch、更新数、EMA、loss系数和缓存哈希。删除判别器时核对保留子网初始化；改变拓扑时记录各自初始化，不声称完整step0相同。 |
| 成本与存储 | 区分准备、编译、纯训练、生成、评分和总时间；记录实际成功更新、峰值显存、GPU UUID。保留全部PNG、像素哈希、逐任务评分、原始日志及有效checkpoint。 |

Test750已用于开发选型，不能称为未接触的盲测集。源图bootstrap不覆盖训练seed方差；多seed均值与标准差单独报告。独立Holdout与Test750分列。

## A：冻结权重推理干预

当前完整矩阵为 **177臂×750＝132,750张**：baseline 9、A1 32、A2 55、A3 29、A4 40、A5 12。实验编号A3不同于解析校准模块A3；校准策略A0表示不校准，也不同于A0图像编码器。

| ID / 臂数 | 科学问题 | 因素与工作点 | 必须报告的比较 |
|---|---|---|---|
| A1 / 32 | 亮度、色度校准是否依赖起点？高频保持是否改善内容？ | raw/E起点×不校准、低频亮度、色度、完整A3、全亮度校准；P s=.85/1/1.5，E-only λ=.90补不校准/完整A3。 | 各指标边际效应、起点×校准交互；“色度主导”或“高频必要”均作为待检验假设。 |
| A2 / 55 | K8的收益来自数量、场景匹配还是特征分量？ | K=1/2/4/8/16；production K8 matched/random/anti与类均值；417D的Oklab27、Haar6、CNX384掩码；P五档.60/.85/1/1.25/1.50。 | 全曲线、分画派和source-paired CI；K1分类更高时列内容代价。K≠8用同一train-side 180 core/画派重聚类，保留FP16特征边界及bank audit。 |
| A3 / 29 | E源高频门控、空间调制、色度预热、噪声如何影响草稿与下游？ | gate=1/正式1−.8λ/0；关闭dec32/64 spatial modulation、.35λ色度偏移、.12λ噪声；E λ=.50/.75/.90/1与P s=1。 | 保留Q32瓶颈的route-off对照；评E-only与P输出。推理分布变化不等于训练部件必要性。 |
| A4 / 40 | 去结构或简化CFG的分类变化在等内容下还成立吗？ | Q32-off、Y16-off、K1、结构同时关闭、1B/2B/3B/no-phi，P五档。 | DINO-C=.50/.55/.61的Top-1/S/LPIPS配对区间；无覆盖或非单调标为无有效估计。 |
| A5 / 12 | 目标来自P条件还是E+A3草稿？二者是否相互补偿？ | 正确/错误P条件×正确/错误草稿完整2×2；s=.85/1/1.5；相同epsilon，错标签与源/真目标无碰撞。 | 四格读数、条件效应及差中之差交互；按真实目标评分，不按错标签改分母。 |

入口为`python -m src.eval.ablation.runner`。每族先生成、释放pipeline、再用独立进程评分。13臂×8任务的生成smoke已通过，但smoke没有正式裁判评分。

## B：损失与数据的同初始化训练对照

| ID | 训练设计 | 预算与实现前提 | 可回答的问题 |
|---|---|---|---|
| B1 | E Patch-SWD on/off×GAN on/off完整2×2，正式full为共同参照。 | 每臂2800成功更新、同seed E step0；补no-GAN/SWD-off第四格，避免三格被误写为完整析因。关闭SWD时保留Moments、LCN、结构损失及对应判别器头。 | SWD、GAN的条件效应及交互，不预设GAN不可或缺。 |
| B2 | 双VGG+CNX vs仅VGG、仅CNX；正式vs LCN-off。 | 2800更新，复用B1正式参照；核验实际forward/loss、保留判别器子网初始化与RNG。 | 判别器互补性和结构损失代价；配置字段存在不等于训练路径已贯通。 |
| B3 | P S10-SWD off、first6、uniform6。 | 3500更新，同seed P step0；采用支持SWD的同一路径，所有臂一致batch/micro。SWD-on不能直接放进当前R6 zero-copy。 | 质量与训练成本取舍；SWD不在推理路径，训练加速不能写为推理加速。 |
| B4 | Pool C 15% vs 0%。 | 3500更新、其余P配方固定；typed config→sampler贯通fraction，保留采样记录。 | 真实艺术锚点对目标/内容前沿的影响，排除旧seed混杂。 |

训练统一走已有`python train.py --config <json>`入口。先在独立源码验证seed、step0、采样和禁用损失的实际图，再部署下一份冻结release；不覆盖A worker源码。短CUDA检查通过后即串行长跑，不另行等待确认。

## C：架构与解码器机制

| ID | 因素 | 公平对照与依赖 |
|---|---|---|
| C1 | Taylor校准、剪枝零步、L1/LPIPS恢复、新增Haar recovery。 | 同一production A0 full decoder+PQC、校准样本、目标宽度与训练池。校准Charbonnier vs Charbonnier+Haar-HF为独立因子。生产S10B recovery仅L1+.5LPIPS(AlexNet,512px)，新HF loss不冒称生产配方。官方SD0 49.49M已找到，但不等于production A0；A0 full、中间ckpt和真实latent/RGB cache尚缺，取得后才能填矩阵。 |
| C2 | E flat约6.7M vs U-Net11.13M；同U-Net route-off、gate-locked。 | 固定2800更新及监督；route/gate臂同step0，flat独立同seed初始化，报告容量差异，避免将拓扑/容量说成纯路由效应。 |
| C3 | P仅Y16、仅Q32、额外32×32源结构。 | 固定3500更新；训练态输入开关与adapter进入实际P forward。no-Y16-input不等于关闭Y16 loss；共享可对应权重、记录新增层初始化。 |
| C4 | Stiefel rank8/16/32/64；DINOv2-small vs ConvNeXt Stage3。 | 先测Gram泄漏/空间布局，再重训匹配投影与E/P。固定P只接受32-channel Q32，不能直接换rank/extractor声称公平质量对照。报告预处理、容量、训练曝光、提取耗时和裁判同源边界。 |

Zero-DINO仅指活跃前向与损失；历史教师/缓存的DINO血缘仍披露。已有Q64+的Gram约.20而空间相关.7912→.7278，不预设更高rank更优。既有负结果保留，C组检验新的受控问题。

## 多训练种子与执行顺序

A继续在3060执行；4090使用独立冻结release推进B合同与训练，之后串行B→C→核心多seed。每seed单独建立E/P step0、数据/RNG和哈希，贯通request/config/train/模型初始化全部seed限制，不只放宽顶层校验。当前B1四格用于现有scratch路径的训练与合同审计；共享G已安排哈希核验，实际noise流一致性未核，不能提前归入严格随机流对照。

2026-12-07 18:48，新独立paired release已核1269源码文件并在tmux等待旧四格完成，接续执行实际seed42/43/44各B1四格和B2 VGG-only/CNX-only/LCN-off，共21个2800更新训练臂；先CUDA smoke，再长队列。typed seed、逐步独立RNG与D子集初始化CPU验证通过。19:06通过CUDA smoke2，19:07开始长队列；19:56已完成seed42 full/off，noGAN开始，1269源码SHA复核0 mismatch。实际跨臂trace与Test750继续验收。B3/B4与C继续保留完整目标，不能把已排队的E矩阵当作整个计划完成。

核心复验为seed=42/43/44的E full、E SWD-off、E no-GAN，以及P full、P SWD-off、P PoolC0；报告各seed、均值与样本标准差。若B1交互成为核心主张，再为另外两seed补第四格。结构改变与同拓扑loss对照分开解释。

A初始总耗时估计14–18小时，包含生成与评分；B/C/多seed尚无当前3060实测速率，不沿用旧22–32小时估值作承诺。每类首臂记录准备/纯训练/评分后再计算剩余ETA，C1取得资产前只列依赖。

## 完成与维护标准

2026-12-07 22:30用户澄清：4090消融可继续，只需保留至少4GiB空闲显存，两个推理服务严禁操作；同卡串行、冻结配置不变。E controller已恢复，P通过外部allocator预算启动器在E21验收后接续；实际全卡free继续巡检，不将PyTorch预算称为硬件显存隔离。

“已配置”“smoke通过”“生成完成”“评分完成”“统计验收”“全矩阵完成”分别登记。每臂通过750行及顺序/600+150结构核验；每族统计完成后登记[结论](conclusions.md)，按项目规则把完整实测点并入Pareto图，Holdout单独标记。

文档更新后每小时短SSH维护一次：读worker/tmux、meta、评分、日志、GPU、磁盘和吞吐，保存本地快照、更新ETA。网络失败记连接未知，不判实验死亡；恢复前核验全机进程、同合同输出与源码。仅worker和队列均停止、无其它3060 GPU任务且身份核验通过时恢复同一队列。保留失败日志，不改活跃batch/precision，不删PNG/ckpt，不重复启动。

## 21:10执行承诺更新

新A177臂全部统计验收并纳入Pareto；不再等待A4/A5。E21继续4090串行训练；P12在独立tmux等待并自动接续B3/B4，每seed3500成功更新，实际CUDA/trace/评分待验。3060转入新训练checkpoint的正式raw-RGB Test750生成与独立评分：预先固定E-only λ=.50/.75/.90/1及E→A3→production P s=1；P训练臂采用production E与P五档.60/.85/1/1.25/1.5，online与fixed994分别记录，不按评分择优。各checkpoint新建独立bundle并重算E/P资产哈希，保留production bundle。同seed同路线统计与跨seed均值/样本标准差分别报告。
