# B/C训练合同与恢复记录

更新：2026-12-07，Asia/Shanghai。用户本轮授权4090参与消融；3060继续原A队列，各GPU内部串行。旧“4090只读”边界由此次授权覆盖，常驻服务不得停止。

## B1当前运行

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
