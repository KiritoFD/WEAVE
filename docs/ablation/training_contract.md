# B/C训练合同与恢复记录

> **11:35 最新合同**：`ssh 3060`→`Administrator@127.0.0.1:42`已实测。batch32 seed42 B1/B2 的40/30个工作点、30000/22500逐任务评分已回收CPU验收；seed43 B1真实生成，B2等待，seed44 B1/B2完成CPU预检并依次等待。四个新release源码1259、裁判24文件SHA及各checkpoint请求锁定；同卡GPU独占、上游DONE与失败门保持。4090 P V4首臂已3500/TRAINED，外部控制器修复JSON/dataclass合同复核后复用该臂并继续SWD-off；训练源码/配置未改，V4双图分块SWD不得混作旧pooled-six同合同对照。详细证据见[进度](progress.md)和[小batch E指标](metrics_small_batch_e_seed42.md)。

> **11:17 连接更新**：本机 `ssh 3060` 已配置为 `Administrator@127.0.0.1:42` 并实测登录预期主机。小batch seed42 B1/B2 远端队列 DONE，分别40/30份 `eval.json`、30000/22500张PNG；逐任务验收与回收仍需执行。下方 11:12 的连接失败为历史观察。

> **11:12 P 队列更新**：E21 的后续 P 初次 V2 索引错误、V3 六图 S10 反向 OOM，失败记录保留。独立 V4 release `/root/Workspace/WEAVE_ABLATION_SMALL_BATCH_P_V4_20261208` 通过 check 和两步 smoke，10:50:09 开始 12 臂串行训练；`B3_full_seed42` 于 11:11 到 2800/3500，尚无 P 臂完成验收。V4 固定 batch64/micro16、3500更新和每卡至少4GiB空闲；SWD 的六张选图改为最多两张分块、每块按选图数加权反传。由于排序/投影损失在合并样本前后不线性，该统计不等于 pooled-six；所有 V4 臂使用同一实现，旧 pooled-six 实验不得与 V4 作严格同合同差值。推理服务与活动 release 保留。3060 连接失败，当前状态未核验。

> **02:50执行更新**：旧batch96seed42 B1/B2共70点评分已回收验收；新batch32 seed42 14权重70点评测已在3060独立release和tmux串行运行，新增外部独占GPU lease，不改冻结模型/裁判/精度。路径、CPU导出绑定、worker及ETA见[当前进度](progress.md)，科学合同新旧分列。

更新：2026-12-08 00:38，Asia/Shanghai。用户重新授权4090并要求缩小batch，覆盖下方23:09禁令；两个推理服务仍不得操作，4090保留至少4GiB空闲。

## 12月8日统一小batch合同与实际启动

原seed43 noGAN从已核SHA的2600断点按原batch96/micro32配方恢复，于00:30完成2800/TRAINED；原E大batch结果累计10/21，源码、配置、resume及online/六EMA全部保留。原队列与原P启动器不恢复；这些结果与新合同分列。

| 队列 | 新合同 | 独立release / 输出 |
|---|---|---|
| E B1/B2 × seed42/43/44，21臂 | batch32 / micro32 / pixel4；2800更新、BF16、原EMA及loss规则 | `/root/Workspace/WEAVE_ABLATION_SMALL_BATCH_E_20261208` / `runs/ablation_small_batch_e_20261208` |
| P B3/B4 × seed42/43/44，12臂 | batch64 / micro16；3500更新、LR=.0003、BF16、原EMA及loss规则 | `/root/Workspace/WEAVE_ABLATION_SMALL_BATCH_P_20261208` / `runs/ablation_small_batch_p_20261208` |

新E由原1269文件冻结源码复制，仅新增配置，1270文件逐项SHA通过；新P由1272文件冻结源码复制，仅新增配置并移除队列batch128/micro32硬编码，typed config仍检查正数与整除，1273文件逐项SHA通过。没有复制共享checkout中的在制模型/C实现修改，也没有覆盖旧活动源码。部署证据及配置SHA见[data/trained_deployment/small_batch_20261208.json](data/trained_deployment/small_batch_20261208.json)。

tmux socket `weave_ablation_small_batch_20261208` / session `weave-small-batch`，外部启动器 `.../WEAVE_ABLATION_MAINTENANCE_20261207/resources/small_batch.sh` 持独占gpu.lock。E CPUcheck及CUDA smoke2通过，smoke峰值14.043GiB；00:35进入正式B1_full_seed42，首400步日志为.362秒/更新。P CPUcheck已通过，CUDA smoke和12臂训练仅在E21全部成功退出后接续；等待不能写为已训练。每worker按当前free−4096−512MiB设置allocator cap，00:35全卡实际free6946MiB；该预算不是硬件隔离，持续核整卡free。

E每臂latent样本曝光从268800减至89600，P从448000减至224000，均不是同曝光预算。冻结E源码确认像素/SWD/GAN仅使用**首micro前pixel4**，每更新像素监督数量不变；只有RNG trace的noise是last_micro_only，不得据此声称D使用最后micro。P PoolC15%的整数数量从19/109变为10/54，Y16逐micro归约也随micro变化；这些变化不是严格数值等价优化。新三seed内各因素严格使用同一新合同，分别报告新旧质量与成本，不能混算配对差或跨seed标准差。首400步只给局部更新速率，整体加速需加初始化、预处理、缓存装载和多EMA序列化，并计入新三seed重新训练成本。

23:59部署补充：B1八权重40工作点已生成30000 PNG并进入独立评分；B2在全新release、独立maintenance/next_e_b2与tmux完成六权重30工作点CPU预检，等待B1全部生成/评分DONE。请求family/seed与预期权重数贯通；上游FAILED拒绝、接续前全机Python空闲/UUID核验、六生成全退出后六评分，原B1活动源码/config/queue不覆盖。B2只读取已训练的4090资产，未启动4090 CUDA。分组巡检快照分别保存，等待状态不算生成开始。

## 23:09 让出4090的历史合同（已被12月8日授权覆盖）

E worker及E/P调度已停止，两个专用tmux已关闭，禁止自动恢复4090训练/评测/CUDA smoke，等待用户重新授权。E9/21 TRAINED，seed43 noGAN中断，周期resume.pt核2600成功更新、401202441字节、SHA-256 b7d1ea467345ff5141411cf83297cd2be480abbbc33b82f0a5047d004220d401；原status仍RUNNING，仅为中断前状态，不能当作完成或当前worker证据。P0/12，冻结源码/config与有效权重保留。23:17复核GPU仅两个推理进程，free20073MiB。

3060八独立checkpoint请求均通过CPU合同验证，1259冻结源码和24裁判文件SHA锁定；全部生成进程退出后才独立评分，online/fixed994分别报告。23:17累计11250 PNG、0 eval，当前生成第四权重。矩阵验收须额外核所有逐任务指标finite；评分成本按组去重，不能以trained_summary状态或重复group_scoring_seconds宣称完成或累计耗时。

## 22:30 历史显存与接续合同（已被23:09让卡要求覆盖）

用户澄清4090仅需留至少4GiB空闲、可启动后续消融，覆盖下方21:56固定占用上限。E原controller已恢复，seed43 full完成、SWD-off运行；两个推理服务不操作，最新free7170MiB。P仅替换未训练的等待启动器，冻结1272源码/config SHA不变；新socket weave_ablation_paired_p_guarded_20261207/session weave-paired-p，外部资源脚本位于/root/Workspace/WEAVE_ABLATION_MAINTENANCE_20261207/resources/。每P CUDA worker从当前free扣除4096MiB及512MiB余量设置allocator fraction，--check跳过CUDA，子训练进程递归使用相同wrapper；不改变数学、batch或精度。CPU预算/--check fixture、远端CPU--check、bash语法和简化检查通过；实际CUDA预算receipt和吞吐须在E21后的P smoke/正式训练中核验。继续巡检实际整卡free，不能把allocator fraction称硬件隔离。

## 21:56 历史显存上限（已被22:30澄清覆盖）

当前4090消融瞬时占用12944MiB；山水1448MiB、另一个DiT推理进程2682MiB。仅操作本消融controller，两个服务不得发信号、重启或改配置；新启动不得超过12944MiB消融预算。E初始化历史max_memory_allocated为14.545GiB，高于当前占用，所以旧自动队列不能未经预算验证直接接续。21:56 SIGSTOP自己的E controller2365433与P等待shell2366440，当前E worker2370969继续完成seed43 full，未暂停训练worker；仅在独立release满足峰值预算后恢复排队，禁止把挂起controller当作故障重复启动。P尚未通过CUDA，等待shell不计训练。

## B1当前运行

22:00补核：E controller2365433已确认T，worker2370969仍R且1200/2800；P shell2366440为S等待，SIGSTOP未核为T，仍受存在的E controller阻止自动接续。恢复时以实际进程状态为准。

独立冻结release为`/root/Workspace/WEAVE_ABLATION_TRAIN_20261207_V2`，1263文件哈希已核；输出为release内`runs/ablation_training_20261207`。tmux socket `weave_ablation_train_20261207`、session `weave-b1`；Python `/opt/conda/envs/cu121/bin/python`，Torch2.5.1+cu121，GPU UUID `GPU-479cbf27-7957-1ecf-37ed-b31fd8efa3ab`。既有山水服务容器PID2172178与宿主PID1156581已匹配，常驻约1.4GB显存，未停止。

四格依次为full、SWD-off、noGAN、noGAN+SWD-off，各2800更新；有效batch96/micro32/pixel4、BF16，EMA保留6条含正式.994，checkpoint每200更新。生成器同step0；有GAN两臂共享完整G/D，无GAN两臂从该资产派生相同G，移除未使用D并重新计算完整state hash，另保存G hash与父/派生文件SHA-256。关闭SWD仍保留Moments、GSS、LCN及启用的判别器头。

V1在2步smoke的初始化阶段因R5错误引用空R4 recipe而失败，未进入长训练。V1源码、日志和失败状态保留。V2只修复R5的配方哈希、resume与checkpoint元数据选择，未把R5转入R4训练分支；CUDA smoke2更新通过，峰值14.543GiB。18:12复查full已于18:01完成2800更新/TRAINED、保存online和六EMA；SWD-off超过1200更新，约.506秒/更新。不得覆盖活动V2源码或配置；TRAINED不是正式评分验收。

## 尚未通过的严格随机流与三seed门

当前JSON顶层`seed:42`是既有R5共享初始化命名，**没有贯通非R6 E实际训练RNG**：G初始化420042，D初始化420343，sampler以SEED_V32=20261132为基种，专用采样器种子为20261165；critic构造还设置了全局随机种子。SWD及GAN开关是否改变下一更新的噪声流尚未核验。当前四格只登记为现有scratch配方的训练和合同审计，不能标为已完成实际seed42、43、44，也不能先称全部噪声流相同。

下个非活动release须贯通request→trainer→G/D初始化→数据/噪声/损失投影的独立随机流，并保存每更新可复核的抽样/噪声证据。同seed各loss臂共享G、数据顺序、有效batch及噪声；43/44需产生不同且可复现的流。先验证合同再计入严格B矩阵及三seed验收；当前训练与失败证据完整保留。

## 恢复验收

当前首次四格串行路径已通过检查，恢复路径另有已知缺口：已完成`TRAINED`不等于`DONE`，旧parser重入会重跑首臂并触发缺失`resume_completed`字段；最终step2800已保存但最终权重序列化中断时，原训练器拒绝`start_step>=updates`。这些尚未修改活动release。

若发生中断，先核实controller/训练子进程退出、同合同与全部checkpoint；逐臂验证status、成功更新2800、六条EMA/online和G hash后跳过完成臂，从未完成臂恢复，不能盲目重启整队列。只在停止的独立release中修复；不删除旧日志、PNG或有效checkpoint。

训练结束尚需同序Test750生成、S10解码、独立裁判评分、source-paired统计及Pareto登记。训练耗时、评分耗时与总耗时分列，跨卡速度不作同硬件比较。

## 实际三seed独立release：CUDA通过，长训练已开始

`/root/Workspace/WEAVE_ABLATION_PAIRED_20261207`于18:48完成1269文件SHA核验，输出`runs/ablation_paired_training_20261207`；tmux socket `weave_ablation_paired_20261207`/session `weave-paired`。旧四格全部TRAINED后，19:06通过check及2更新CUDA smoke，19:07启动21臂长队列。19:56controller2365433及noGAN worker存活，1269源码SHA复核0 mismatch；原V2正常退出、山水服务保持。

新`paired_rng=True`通过typed config→recipe→E/P训练器传真实seed；SHA256按seed/stream/step派生独立数据、噪声与损失投影流。E保留CNX/RGB固定投影的刷新频率，VGG投影仍逐步生成；P分离数据、目标、条件drop、Y16 augmentation、tau、噪声与loss抽样。默认False保留历史路径；旧活动V2未修改。E只在日志间隔记录实际数据/噪声hash到rng_trace.jsonl，噪声字段明确为最后micro，不能声称覆盖整个有效batch。

每seed安排B1 full/SWD-off/noGAN/noGAN+SWD-off和B2 VGG-only/CNX-only/LCN-off，共21臂，每臂2800更新。共享该seed完整G/D step0；子集D只保留对应heads/proj key并重算state hash，G逐张量相同。Moments保持开启，因此仅CNX判别器仍保留VGG pixel SWD，不将两种因素混改。恢复跳过TRAINED前核规范化请求、最终resume更新/init hash及全部最终权重，不能仅凭同名目录跳过。

CPU验收：32项既有训练回归通过；实际E sampler四格×5步配对、42/43/44区分、恢复按step重建、D子集strict加载及final补齐fixture通过。P Pool C比例已贯通typed配置/wrapper；0%不读该资产，15%保留原比例，B3/B4尚未排入当前E队列。CUDA smoke2和首两臂实际训练已通过；seed42 full/off各2800更新，共同init hash为`4a253f77f7061e79eb4b3ed7573452be3168ddc177a1ac43f9ed684db835acca`，resume_final step2800、online及六EMA字节SHA存于本地`runs/ablation_maintenance/paired_final_20261207T2000.json`。完整跨臂trace和Test750仍待验收，训练完成不能写成B/三seed完成。

P实际trace尚未写磁盘，周期resume为`<arm>_resume.pt`而wrapper尚未选择它；下一独立P release须补两项，再挂每seed full(first6+PoolC15)/SWD-off/uniform6/PoolC0各3500更新。当前E活动release不修改。

## 21:10训练及P接续核验

paired E seed42四格已2800/TRAINED；resume_final step2800、online/fixed994文件SHA与1269源码SHA复核并回收，正式raw-RGB质量评分待做。full/off日志step1/400/800/1200/1600/2000/2400/2800数据/最后micro噪声hash一致；E trace不覆盖有效batch全部noise。B2 VGG-only实测约.484秒/更新，20:55真实worker2366729/controller2365433及GPU存活；山水服务保留。

P已部署独立release `/root/Workspace/WEAVE_ABLATION_PAIRED_P_20261207`（1272源码SHA已核），输出runs/ablation_paired_p_training_20261207，tmux socket weave_ablation_paired_p_20261207/session weave-paired-p。20:17启动shell2366440，20:55仍WAIT_FOR_PAIRED_E；E21全部TRAINED、规范化请求、step2800及online/六EMA检查通过后才自动check、CUDA smoke2和12臂长队列。每seed42/43/44为B3 full（SWD-on first6 PoolC15）、SWD-off、uniform6及B4 PoolC0，各3500更新、batch128/micro32/BF16；online/六EMA保留。P CUDA和实测ETA尚待。

CPU32回归、full-batch实际trace/采样、周期resume与step3500序列化中断→final补齐→verify_trained通过。Pool15 self计数28/18/18/18/27，Pool0为33/21/21/21/32；共同109个self前缀按相同RNG抽样，保留ER/Uki原1.5×权重，Pool0不读取无关锚点资产。P变体默认全路径相同batch/precision，未切换R6 zero-copy。生产代码提交3a18d7e9，不覆盖当前E release。
