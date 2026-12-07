# CLEAVE 消融进度

最新人工核验：2026-12-07 20:00（Asia/Shanghai）。自动快照见`runs/ablation_maintenance/latest.json`；快照之后的状态以再次远程读取为准。

## 当前状态

**新A的baseline9+A1 32+A2 55+A3 29共125臂已回收并验收；3060已有165完整生成臂，正在评分A4。4090原scratch四格全部TRAINED；实际seed42/43/44的21臂B1/B2长队列已通过CUDA smoke并运行，seed42 full/off已TRAINED。** B3–B4、C及三seed训练/评分未完成，完整目标仍以[计划](plan.md)为准。4090 GPU使用权限来自用户新增授权；常驻山水服务保持运行。

| 层级 | 已核验状态 |
|---|---|
| 历史冻结权重 | 25/25臂，每臂750同序任务已核；14臂保留PNG/meta，其余11臂保留评分但原像素不可再核。 |
| 新生成smoke | 13代表/锚点臂×8任务通过；不包含正式裁判评分。 |
| 新全量队列 | 02:56:16开始，177臂×750=132,750张；baseline9、A1 32、A2 55、A3 29、A4 40、A5 12。 |
| 03:18生成证据 | P baseline s=.60/.85/1/1.25各750张完成；其后臂正在运行。首臂387.4秒含编译，后续182.3/188.5/193.6秒。 |
| 新评分/统计 | baseline/A1/A2共96臂已核验750同序唯一task、150源图、600Cross+150Same、分画派Cross120、逐指标有限性、PNG meta/arm合同/checkpoint/manifest哈希及汇总复算。17:41远端已有124份eval，但A3整族summary尚缺；未回收部分不计入验收。 |
| 中断与恢复 | 11:36全机无Python，GPU605MiB/6%；裁判CLIP resize报DefaultCPUAllocator无法分配1.2MB；24GB RAM及1GB固定pagefile，原tmux socket消失，Windows启动时间表明此后机器重启。11:59恢复controller19528，12:04评分退出后generator13780存活；12:08 tmux pane795、源hash及GPU UUID匹配，6958图、9完整臂，A1在生成。 |

此前 **12月7日17:00–21:00** 的初始ETA已撤回；12:08的9–14小时估计保留为历史记录。恢复日志的首次A1/P生成中位约108.1秒/750，A2约109.5秒，A3 E-only约38秒；本轮评分约49.5秒/750。17:41尚有53臂未完成生成，并需要已完成PNG的重入核验、后续评分和族统计，**剩余A暂估3–5小时，即20:40–22:40**；不是整个A/B/C/三seed目标的ETA。重入中13–25秒的已完成臂日志是PNG hash验证，不能计为新生成。

4090 B1 full的400/800/1200更新实测平均0.501/0.515/0.520秒/更新；单臂2800更新的纯训练约24分钟。四臂总训练初估1.3–2小时（不含正式评分、随机流合同补核与B/C/三seed）；后续SWD-off/noGAN实际吞吐分别记录，不把首臂速度乘所有阶段当最终ETA。

18:12双卡复查：3060 controller7280/generator20872存活，124完整生成臂、124份eval、3份族统计；log继续逐臂验证旧PNG，不能以计数未增加判断已停止。4090 full已于18:01完成2800更新，保存online/六EMA并产出TRAINED；SWD-off超过1200更新，实测约.506秒/更新。后续两格noGAN尚未运行，当前四格训练剩余暂估45–75分钟，不包含评分或严格RNG补核。

18:20核实3060已退出，最后a3_no_noise_p_s100的7张未登记PNG与重新计算结果不同；原552条登记前缀保留，7图另存maintenance/unmanifested-20261207T182913，保留字节哈希与原meta。归档首次因PowerShell默认编码错误移动了部分已登记重音文件名，12图全部还原后用显式UTF-8重新区分，无图片删除。18:29恢复；18:37确认125完整生成/评分臂、4族统计及94126张登记PNG，真实worker存活，A4已进入生成。外部handoff复用完整meta+已核eval，避免重复计算/解码已评分完整臂；冻结13源码、像素合同、batch与precision不变。

18:48已回收A3并验收累计125臂，完整指标和Pareto更新。4090已进入第四格noGAN+SWD-off，前三格TRAINED；新的paired release 1269文件SHA已核，tmux socket weave_ablation_paired_20261207/session weave-paired、shell2365131正在WAIT_FOR_V2，不是新训练存活证明。21臂包含每个实际seed42/43/44的B1四格及B2 VGG-only/CNX-only/LCN-off；待旧四格完成才核状态、执行2更新smoke并启动。新队列训练暂估7–10小时，从实际启动计时，正式评分另计；CPU32项回归及实际sampler/RNG隔离、D子集严格加载通过，CUDA smoke尚未运行。

19:51–20:00复核：3060身份/13源码hash匹配，controller16008/referee6788和tmux存活，165完整生成臂、123750登记PNG；A4全部生成，126份远端eval、4份族统计。评分首臂47.6秒/750，A4剩余评分约半小时，随后A5生成/评分与统计；A剩余暂估1–2小时，约21–22时完成，仍须整族回收验收。

4090旧四格全部2800/TRAINED、online及六EMA保留，正常退出；新release于19:06通过CUDA smoke，19:07开始21臂。seed42 full在19:31完成2800更新，SWD-off在19:55也TRAINED，noGAN开始；full/off纯训练24.47/23.79分钟、峰值14.545/14.489GiB。1269源码SHA复核0 mismatch，controller2365433及真实Python存活，山水服务2172178仍运行。两完成臂共同init、resume_final step2800及online/六EMA文件SHA已核；日志间隔的实际采样/噪声配对另核。训练预计12月8日02–05时结束，Test750评分另计，B2首臂实测后再修正ETA；原四格仍只计历史scratch路径审计。

本轮16:51/17:00连接拒绝均已落盘UNKNOWN，17:08恢复后核实全机无Python、无消融GPU worker，发现原错误为`RuntimeError: can't start new thread`；124完整生成臂、93552张已登记PNG、96评分，原日志保留。17:11同合同恢复，17:41 controller7280、generator20872与tmux存活，124评分。系统pagefile当前2GB，不能继续沿用最初1GB状态；未更改活动batch8/referee16或精度。

## 运行与恢复定位

| 项目 | 当前值 |
|---|---|
| SSH | `ssh -p 42 Administrator@127.0.0.1`，Windows hostname USER-20250629DN |
| 冻结源码 | `I:\Latent_Style\WEAVE_ABLATION_20261207`；1253文件SHA-256核验，0 mismatch；活动目录不可覆盖。 |
| 输出 | `E:\WEAVE_ABLATION\phase_a_full_20261207`；同级smoke目录不能计入正式结果。 |
| Python | `C:\Program Files\Python312\python.exe`，Torch2.11.0+cu128/CUDA12.8 |
| GPU UUID | GPU-e5246026-3194-ef25-6d57-b0d17d33c780，12GB |
| tmux | Ubuntu-22.04，socket weave_ablation_20261207，session weave-ablation，pane145305；keepalive interop `/run/WSL/179_interop`，不依赖SSH连接；当前持久keepalive由计划任务WEAVE-Ablation-Interop-20261207维持，运行中不得停止。 |
| 状态/日志 | release内logs/queue.status、full.log、full.err.log、launch_receipt.json、source_verification.json |
| 本地原始证据 | `runs/ablation_launch_20261207/`，含部署、合同、smoke日志和启动receipt |

生成batch8，裁判microbatch16，compile=reduce-overhead。每族生成完释放pipeline，再启动独立裁判。当前保留全部PNG与像素hash；旧25臂自动删图和batch32优化属于历史，未应用到新177臂。

## 各阶段与直接下一步

| ID | 状态 | 下一步验收/依赖 |
|---|---|---|
| A1/A2 | 32/32与55/55评分及meta/统计已回收验收 | 完整指标见[新矩阵指标](metrics.md)，同强度结论与等内容结论分开。 |
| A3 | 29/29臂评分/meta/统计已回收验收 | 全部工作点见metrics.md，训练因果与等内容结论继续分开。 |
| A4 | 40臂五档曲线在队列内，无新matched-C结果 | 共同覆盖、单调约束、每次bootstrap重算，报告有效次数和invalid。 |
| A5 | 12臂完整2×2在队列内 | 四格task顺序、错标签无碰撞、因素效应及交互。 |
| B1 | 原V2四格TRAINED；paired CUDA smoke通过、seed42 full/off已2800/TRAINED，noGAN运行 | 实际RNG、noGAN派生G哈希与正式评测尚待核验；不能计为严格B1/三seed完成。 |
| B2 | 实际seed42/43/44三个变体在活动paired队列后段，尚未训练 | 同G、完整D按保留key裁剪/重hash；Moments保持开启，VGG SWD保留。 |
| B3 | 未运行；SWD-on不兼容当前R6 zero-copy | 独立release支持SWD的同一路径、同micro/batch，先测显存/吞吐。 |
| B4 | Pool C资产与typed fraction→sampler已贯通，CPU验证通过，未训练 | 补P实际trace与周期resume，再在独立release跑15%/0%。 |
| C1 | production A0 full、中间decoder、latent/RGB cache尚缺 | 只读查找4090资产；官方SD0不能填production A0同起点格。 |
| C2/C3 | 训练开关未完成 | 独立代码核验forward/梯度、共享权重及新层初始化；不覆盖A源码。 |
| C4 | rank32生产路径；配套重训未完成 | 先Gram/布局probe，再匹配rank/extractor的generator训练。 |
| 42/43/44 | 核心三seed未完成 | 贯通全部seed/init/RNG限制，各seed独立共享step0。 |

## 历史证据与实现验收

历史25臂来自3060的runs/ablation_v35_contrib_3060/measured/*/eval.json，同序750唯一task-id、600Cross+150Same；原日志以ALL DONE in 139.0m收尾。完整汇总为[3060_v35_ablation_full.json](../exp/data/3060_v35_ablation_full.json)。它验证历史矩阵，不替代新A/B/C验收。

历史P8/P9c的[等内容结果](../exp/data/p9_anchor_equal_content.json)来自22份同序评分、150-source/2000次bootstrap，与冻结部署25臂分列于[结论](conclusions.md)。生产S10B为Taylor剪枝后L1+.5LPIPS恢复，Haar-HF仅参与校准，C1已更正。

新A入口在src/eval/ablation/，覆盖bundle/code合同、逐batch像素hash与prefix resume、K-bank audit、A4等内容、A5交互统计。CPU回归14 passed；默认E state dict、初始化及route保持不变；随后3060生成smoke通过。正式评分和全矩阵验收待产物证明。

## 系统内存修复与证据边界

初次裁判按8图meta batch流式读取，并非750图一次载入；原生成进程删除pipeline后仍驻留，无法保证Dynamo/Inductor及CPU提交内存释放。外部src/infra/ablation/handoff.py在有pending评分时写带本次token、PID、contract的receipt，生成进程以73退出后才启动原裁判；已存在eval先核任务顺序及750/600/150，再调用原summary逻辑。活动release的13个源码hash、batch8/referee16、精度、任务、epsilon、PNG均不改动；不切换CLIP slow processor。外部脚本和状态在E:/WEAVE_ABLATION/maintenance，原错误日志保留。

巡检的Get-Content日志含PowerShell ETS附加属性，Depth8 JSON展开PSDrive/PSProvider造成内存暴涨；现以ToString剥离附加属性。仅允许精确识别并终止本轮遗留巡检进程，训练、裁判、tmux及其它任务不动。超时和连接失败落盘为UNKNOWN并非零退出，不能重复启动。

## 每小时维护

当前chat每小时维护已更新为双卡并核验ACTIVE，automation ID fad186d2-11d3-46c9-8d66-7ed585e8894b；完整目标验收后PAUSED。提示已移除旧4090 GPU禁用限制，加入V2定位、RNG边界和恢复缺口。每轮短连接返回小型JSON，保存于runs/ablation_maintenance/，核对全机进程、tmux、meta、评分、族统计、GPU、磁盘和日志。不能以stale FULL_RUNNING、单次SSH失败或低利用率推断实验终止。

worker活动时只记进度并回收完成评分，不改活跃源码/配置、batch/precision，不重复启动，不清理PNG/有意义ckpt。明确死亡后先核对源码、输出合同、其它GPU任务与失败日志，再恢复原合同。每族评分完成即更新结论/Pareto；下一阶段沿用单卡串行规则。全部A/B/C/核心三seed验收、文档/图表更新完毕才结束维护。

## 提交记录

- fdda0bdc：可恢复V35部件消融与CPU回归；既有历史文档hook与本次范围不匹配，单次提交绕过，未改无关历史文件。
- 4c7809f：3060全量队列进度和暂定ETA。
