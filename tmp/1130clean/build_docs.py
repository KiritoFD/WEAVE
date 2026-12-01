import csv, json, re
from pathlib import Path
from collections import defaultdict

ROOT=Path('G:/WEAVE')
DATA=ROOT/'docs/1130clean/data'
TMP=ROOT/'tmp/1130clean'
INV=json.loads((DATA/'remote_inventory.json').read_text())
CACHES=json.loads((TMP/'remote_cache_inventory.json').read_text())
E=json.loads((TMP/'weave_evidence.json').read_text())
WS=json.loads((TMP/'workspace_dirs.json').read_text())
TMPDIR=json.loads((TMP/'tmp_dirs.json').read_text())
REC=E['json_records']
def gib(x):return f'{x/2**30:.2f}'
def csum(path):
 rows=[r for r in CACHES if r['path']==path or r['path'].startswith(path+'/')]
 return sum(r['allocated'] for r in rows),sum(len(r['files']) for r in rows)

phases=[
('V5–V9','ScoreDiff、N2C 与解码基线','V6–V9 历史报告、metrics.csv','建立 latent 编辑与 S10 评测基准；早期实验结果按各阶段评测协议解释。','最终基线/代表模型留存；输入与裁判缓存保留。'),
('V10–V14','KDE score、检索目标、DINO 密度、GCL、DWT 与语义表征','v10–v14 RESULTS','KDE恢复收益主要通用；检索方向不能当作分布梯度；DINO patch 语义强于局部 DWT。六种手工/score路线未成为生成主线。','保存关键反例和代表 checkpoint；同轨迹训练快照可裁剪。'),
('V15–V18','FM 扩容、结构约束、去风格门与双流诊断','V15–V18 RESULTS','自配对生成能力不等于跨风格编辑；高源保留端源画派锁定明显。V17 P2_S4 13.33%，V18 自配对约18.67%。','训练端点及关键机制对照留存；paired pools/raw/measured 是证据。'),
('V19–V21','PRISM-1、VGG/SWD solver、Core-SLF、1-shot 与 Stiefel Q32','V19/V20/V21_RESULTS.md、MASTER_LEDGER','V19 PRISM-1 Cross600 44.33%；V20 D1 Core-SLF 64.00%；V21 1-shot 52.83%，内容与风格存在交换；Stiefel 将二阶 Gram 泄漏降至随机探针线。','代表模型与特征缓存留存；raw 与评测逐任务分数作论文证据。'),
('V22','T矩阵、T4S同轨迹时长曲线与reference adapters','v22/PROGRESS.md','T4S step1200/1500 Top1=73.67%，3600=65.67%；T1–T5、T4L、E97/E99均为不同臂，不能按同名或目录合并。','T4S至少保留1500峰值与3600末端；其他独立臂保留。'),
('V23–V26','内容保持、真参考One-shot、EditFlow与teacher lineage审计','V23_RESULTS、V24_PROGRESS、V25_ABLATION_LEDGER、V26_RESULTS_SUMMARY','修正监督锚点、教师配方及参考Value负迁移；V26早期F2=11%因教师方向反置作废。','监督对与cache包含可复现实验数据；保留。'),
('V27','PRISM统一学生、Flow-PnP与Stage1/2诊断','exp1123文档、runs/v27_mainline JSON','Euler 53.17%；四步时间格拟合52.50%；Q32起点55.17%；起点+空间时钟54.83%。真实端点小样本350步对照不证明大规模配对突破。','teacher/aligned/shuffled、sharp-bridge是不同干预臂；都保留。raw/teacher inputs受保护。'),
('V28','A/B/C教师池、一致teacher与one-NFE学生传递','v28/PROGRESS.md、学生results.json','V22_clean 1-NFE l100=58.67%；最终双seed 3500约58.5–58.67%；近端1/2步另达65.17/71.17%，属于推理精修结果。','每个独立teacher/seed的final保留；EMA中间点仅当同轨迹且结果已落盘才删。Pools完整保护。'),
('V29','BigLittle P主干、Pool C、SWD/Gamma/continuous与solver','phase1_summary、arm_report、phase4_final_audit','多臂3500常好于5000：P2b s100 71.17→66.83%、P3 72.67→67.17%、P4 75.50→70.83%。各P1/P2/P2b/P3/P4为不同臂；seed0/1应保报告选定的step3500。','不同臂终点/最佳点留存；仅过早评估快照可按逐文件清单删。'),
('V30–V31','强度分离/局部释放与EditFlow/NeutralBridge/RCSM','exp/v30、v31源码与measured','已定位部分候选失效和结构/风格权衡，没有替代现役前沿的闭环证据。','实验终点和反例留；cache/raw/measured全部保留。'),
('V32–V33','Zero-DINO E/P、K8/Q32与Q64+语义控制诊断','v32/v33报告与arm_report','V32 s085 C=.6010/S=.5266/Top1=62.33%。V33 Q64+增益未显著；32×32语义条件增加内容但没有同内容前沿收益，按门槛停止后续联合训练。','V33同臂step3500作为端点；评测快照可删；结构bank和measured保留。'),
('V34–V35','A3起点、44.54M Q32容量、P0–P9系统因果审计','V34_FRONTIER_REPORT、V35_FINAL_REPORT','V35 Cross600 s100 Top1=69.67%、s150=91.17%；Same150 94.7–97.3%；matched-C四点ΔDINO-S均值+0.0157。P5步数曲线在3500 EMA达69%，至7000为63.5%。','部署权重、关键曲线点、raw/measured/calib/holdout证据全部留。'),
('V36–V37','开放域One-shot与同曝光续训','V36/V37报告与OVERALL_REPORT','V37没有形成V36替代；Artist/Movement留出、人评及LPIPS有效性限制按阶段报告保留。','正式权重与留出证据留；与当前R4续跑隔离。')]
lines=['# WEAVE 实验考古与资产处置台账','',f'> 4090 只读快照：{E["created"]}。R4续跑仍运行（PID 1962659），其代码、配置、manifest、输出、恢复点均排除在清理范围外。','', '## 实验演进与结论','', '| 阶段 | 实验主题 | 证据入口 | 结果与结论 | 处置原则 |','|---|---|---|---|---|']
for row in phases:lines.append('| '+' | '.join(row)+' |')
lines+=['','## 4090 runs 占用','',f"`runs/` 的 inventory 合计 {sum(x['bytes'] for x in INV['run_roots'].values())/2**30:.2f} GiB。目录下结果图、measured分数、cache和模型权重混放；不得按 `vXX` 根目录整体删除。","",'| Run root | GiB | 文件 | 角色 |','|---|---:|---:|---|']
roles={'v35_final':'定型模型、P0–P9 raw/测量、holdout与校准','sparse16_cleave_16h':'稀疏16实验臂与生成latent/测量','v27_mainline':'Stage 1/2模型、teacher输入、raw结果','v34_frontier':'A3与容量Pareto、独立holdout','v33_semantic_control':'P0/P1/P2诊断及完整750评测','r4_recipe_tuning':'R4续跑父资产，活动实验保护区','v26':'长时负结果与One-shot阶段资产','v31_editflow':'EditFlow/NeutralBridge结果','v25':'大量png结果及reference特征/教师缓存','v23':'渲染评测图与历史模型','v32_nodino':'Zero-DINO E/P训练/结构bank','v24':'reference Value和teacher实验','v27':'历史One-shot/编辑对照','v20':'PRISM-Pro/Core-SLF权重、缓存和输出','v22':'T4S及T矩阵实验、测量输出','v28_unified':'A/B/C pools、one-step学生与评估','v30_decoupled':'中间强度/损失解耦实验','v19':'PRISM-1及solver输出','v18':'训练与测试特征池cache','v21':'Stiefel参考cache与评测输出','v29_biglittle':'BigLittle多臂训练与评测'}
for k,v in sorted(INV['run_roots'].items(),key=lambda t:-t[1]['bytes']):
 if k in roles:lines.append(f"| `{k}` | {gib(v['bytes'])} | {v['files']:,} | {roles[k]} |")
lines+=['','## checkpoint 处置规则','', '- 一个 checkpoint 只有在明确同初始化、同随机种子、同配方的连续训练序列中，且保留的最终/峰值/末端恢复点与逐步指标齐备时，才能删。', '- 不同消融臂、不同初始化、种子、监督池或 solver 的权重永远分开判断。模型快照以外的 `pairs.pt`、teacher、Pool、raw、latents、measured、holdout、calib 不纳入本次清理。', '- V35 P5 4500/5500/7000 是过峰曲线的对照，不删；R4目录不动。', '', '候选逐文件清单：[checkpoint_cleanup_log.csv](data/checkpoint_cleanup_log.csv)。执行前重新 stat；删除后保存原始路径、大小、时间与实际 `df` 变化。']
(ROOT/'docs/1130clean/01_WEAVE_experiment_archaeology.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

details={
'runs/v18/cache/ccf_pool_cache.pt':'train 4400/holdout 300 latent、sid、canonical IDs、C64/Y64、DINO16；另有style bank与luma projection。V18 builder用本地RGB/latent及冻结特征模型产生。大量V24–V35训练器读取。',
'runs/v18/cache/test750_struct_cache.pt':'test750源图C64和DINO16结构表示，由V18固定任务列表生成；后续评估共享。',
'runs/v21/cache/v21_stiefel_ref_cache.pt':'train/holdout/test750 Q32、Y16/Y32，W_stiefel/W_RGB、ref特征、core邻居；`exp/v21/stiefel_ref_cache.py`从4400训练画作、ConvNeXt及V18 pool构造，供V27–V35复用。',
'runs/v19/cache/v19_foundation.pt':'正交纤维/画派先验与训练特征，由V19 train-only foundation构建；V27/V28/V29仍读取。',
'runs/v20/cache/core_knn_bank.pt':'K=8子模式、core-180索引、subscene/exemplar latents及ConvNeXt tokens；`exp/v20/submode_patchswd.py`在训练集内kNN选中心。',
'runs/v20/cache/vivid_submode_bank.pt':'vivid风格子模式原型与exemplar token，由训练集特征筛选生成。',
'runs/v20/cache/flash_distill_pairs_core.pt':'2500条训练src/sid/tid/z_star监督对，教师输出，供Flash student蒸馏。',
'runs/v22/cache/t4_latents_750.pt':'750个V22 T4终点latent，源自V19 raw或重新生成；保留模型/solver同任务对应关系。',
'runs/v24/cache':'V24 p0 base latent、V16 CNX feature、M5 1200 clean bridge对和reference teacher pairs；基于V9/V18/V21缓存及teacher生成。',
'runs/v25/cache':'4400训练latent/anchor、ref teacher pair版本与诊断JSON；`precompute_train_latents.py`、`reference_teacher_v2.py`生成。ref_feats 1778个hash-keyed参考特征文件约2.79 GiB供参考图编码复用。',
'runs/v26/cache':'V22Dual crossstyle教师latent输入；sd0_vae_full是SD0 VAE权重+config，属模型依赖。',
'runs/v28_unified/pools':'Pool A/B/C/V22_clean及shards。A是T1/T4 hiC/mid/hiS合成教师终点；B是T2 teacher；C包含反向去风格源→真实目标、forward teacher和shuffled real因果臂；V22_clean以T4 Peak1500和P1锚生成。入口`phase2_pools.py`、`t3_reverse.py`、`phase3_4_5.py`。是训练监督数据。',
'runs/v28_unified/cache/pure_train_subschool_bank_k12.pt':'每画派12个样本的灰度/scene/Q32/VGG/CNX/Oklab/Haar特征；`tto_ablation.py`从train-only代表图建立。',
'runs/v27_mainline/cache':'Stage 1便宜anchor、Stage2 teacher和Part Bank，不是中间权重；依赖`exp/v27_single/unified`构建器。',
'runs/v27_mainline/prism1_unified/cache':'teacher_*.pt为统一学生训练时多个teacher条件输出，由`unified/cache.py`产生。',
'runs/v29_biglittle/cache':'ecore_zE_750是750生成latent；k8_raw417_bank是4400×417 FP16特征/中心。V29 RGB-DINO来源，不能替代V32 CNX K8。`phase0_scout.py`构建。',
'runs/v30_decoupled/cache/v30_edge_interior_cache.pt':'4400个edge-16/inside energy/子类路由及Pool C辅助响应，`p12_train.py`由V18/V21原缓存构建。',
'runs/v31_editflow/cache':'Pool C 五画派版与RCSM region bank，供EditFlow/NeutralBridge监督，`data_5style.py`生成。',
'runs/v32_nodino/cache':'CNX Stiefel train/holdout Q32与W(约1.03GiB)、K8 bank、E raw stats；`build_cnx_assets.py`生成。属于后续系统依赖。',
'runs/v33_semantic_control/cache':'routing/energy、Q64+hi32、style perturbation cache，`assets.py`基于V18/V21/CNX构建。',
'runs/v34_frontier/cache':'4400×417/684/1101/6144实例特征、knn8、analytic P_Y/P_C先验，供A3与路由；train-only实例与先验由stage A/train_common生成。',
'runs/v35_final/p2/cached_latents':'E/P s075/s085/s100/s150相同750 latent，用于decoder同latent对照，`p0_p2_evals.py`导出。',
'runs/v35_final/p9/cached_p8_latents':'P8 E+A3、P-Core/wrong-target latents，供P9相同decoder与因果审计；`p9_paper_audit.py`写出。',
'runs/v35_final/cache/content_ablation_reps.pt':'内容条件/代表画作固定特征，用于共享主干消融。',
'runs/sparse16_cleave_16h/latents':'166实验臂×750生成latent，为大矩阵Pareto结果，不是可删中间ckpt。',
'runs/v35_final/calib':'train_calib_300样本与P6多档RGB/latent/测量，校准ws/wc/dtau/steps；独立于测试集。',
'runs/v34_frontier/holdout':'150独立留出源×5目标task spec及6臂raw，用来作品级holdout评估。',
'runs/v35_final/holdout':'V35 final/seed2的holdout spec、RGB/latent、measured及逐任务裁判输出。',
'runs/v29_biglittle/measured':'750逐任务features/eval与Cross600/Same150 summary，由冻结measure子进程生成；模型质量数值证据。',
'runs/v35_final/raw':'V35多臂模型图像RGB+latent及metadata；RawWriter/S10生成，含反事实对照。',
'runs/v33_semantic_control/raw':'V33诊断输出RGB和latent；各目录对应arm及tau/错误标签条件。',
'runs/sparse16_cleave_16h/raw':'Sparse16不同配方的RGB+生成latent，和测量汇总一一对应。',
'runs/v27_mainline/raw/followup':'teacher/aligned/shuffled与sharp-bridge三臂图像/latent；不同监督条件不可合并。'}
cl=['# WEAVE 缓存资产与生成来源','',f'> 元数据快照 {E["created"]}。扫描38,210个模型/张量文件，记录stat、mtime、inode、大小但不hash；173个代表缓存读tensor shape/dtype（CPU mmap）。未做CUDA工作。','', '## 分类规则','', '- `cache/latents` 保存训练输入或模型特征（可能包括训练数据索引）。', '- `pools` 保存蒸馏教师/真实目标和对照训练监督。', '- `raw` 保存图像输出和latent；常见批次有 `ids`、`rgb_u8 [N,3,512,512]`、`z_final [N,4,64,64]`。', '- `measured` 保存裁判的逐任务评分、features和汇总，依赖raw再计算；holdout/calib/inference具独立数据划分或参数选择意义。', '- 本次缓存/派生资产一律保留，运行中R4路径也保留。','', '| 4090路径 | 实占 GiB | 内容、生成来源与依赖 | 决策 |','|---|---:|---|---|']
for p,desc in details.items():
 size,n=csum(p)
 cl.append(f'| `{p}` | {gib(size)} ({n:,} files) | {desc} | 保留 |')
cl+=['','## 全目录机器索引','', '完整逐目录/逐文件清单在 `tmp/1130clean/remote_cache_inventory.json`（调查工作文件，不入Git）；按run root查对应实验阶段，再查该目录同名臂的报告和JSON。raw/measured文件本身在4090保留，避免重复拷贝数百GiB。','', '## 代码生成入口','', '- V18/V19/V20/V21：训练pool、foundation、core-kNN与Stiefel cache builder。', '- V24/V25：latent预计算及reference teacher/features。', '- V28：`exp/v28_unified/phase2_pools.py`、`t3_reverse.py`、`phase3_4_5.py`。', '- V29–V35：各实验目录`phase0_scout.py`、`data_5style.py`、`build_cnx_assets.py`、`assets.py`及V35 eval导出入口。', '- raw/measured：各实验`RawWriter`写批次，再由独立`src.eval.measure`裁判执行器产出逐任务测量。', '', '训练池/任务spec、test750和holdout源、模型权重、预训练backbone、S10、裁判features都不是可以随意再生成的临时文件；若需释放更大空间，应先提出逐资产恢复方案。']
(ROOT/'docs/1130clean/02_WEAVE_cache_provenance.md').write_text('\n'.join(cl)+'\n',encoding='utf-8')

# Same-seed trajectory-only deletion candidates. Keep best/measured endpoints, and never mix arms.
files=E['binary_files']; by=defaultdict(list)
for x in files:
 if x['path'].endswith(('.pt','.pth','.ckpt','.safetensors')):by[x['path'].rsplit('/',1)[0]].append(x)
delete=[];keep=[]
def add_group(path_end,pat,retain,why):
 for d,items in by.items():
  if not d.endswith(path_end):continue
  xs=[x for x in items if re.search(pat,x['path'].split('/')[-1])]
  for x in xs:
   ent={**x,'why':why,'retain':';'.join(retain)}
   (keep if x['path'].split('/')[-1] in retain else delete).append(ent)
# Same-seed V22 T4S duration trajectory only: keep peak (1200/1500) and terminal 3600.
add_group('runs/v22/tmatrix',r'slf_T4Ssnap\d+\.pt',['slf_T4Ssnap1200.pt','slf_T4Ssnap1500.pt','slf_T4Ssnap3600.pt'],'Same T4S initialization/seed/recipe; retain best measured window and terminal overfit evidence.')
# V28 student runs: keep explicit final, full resume, latest saved EMA, results and configs. Earlier EMA only.
for d,items in by.items():
 if not d.startswith('runs/v28_unified/students/'):continue
 names={x['path'].split('/')[-1] for x in items}
 finals=[n for n in names if n.endswith('_final.pt')]
 emas=sorted((n for n in names if re.fullmatch(r'ema_s\d+\.pt',n)),key=lambda n:int(re.search(r'ema_s(\d+)',n).group(1)))
 if not finals or 'resume.pt' not in names or not emas or d+'/results.json' not in REC:continue
 keep_names={finals[0],'resume.pt',emas[-1]}
 for x in items:
  n=x['path'].split('/')[-1]
  if n in emas:
   ent={**x,'why':'completed single V28 training lineage; final/resume/results exist; retaining latest EMA for local comparison.','retain':';'.join(sorted(keep_names))}
   (keep if n in keep_names else delete).append(ent)
with (DATA/'checkpoint_cleanup_plan.json').open('w',encoding='utf-8') as f:
 json.dump({'created':E['created'],'scope':'same training lineage checkpoints only; all caches/raw/measured and R4 protected','status':'verified candidates, ready for exact re-stat and deletion','hashing_used':False,'delete':delete,'keep':keep,'delete_file_count':len(delete),'delete_allocated_bytes':sum(x['allocated'] for x in delete),'protected_roots':['runs/r4_recipe_tuning/**','runs/r4_day_20261130*/**','runs/**/raw/**','runs/**/cache/**','runs/**/latents/**','runs/**/pools/**','runs/**/measured/**','runs/**/holdout/**','runs/**/calib/**','runs/v35_final/p1/ckpts/**','all different-arm weights','all final/resume/selected checkpoints']},f,ensure_ascii=False,indent=2)
with (DATA/'checkpoint_cleanup_log.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['action','path','logical_bytes','allocated_bytes','reason','retained'])
 for x in delete:w.writerow(['DELETE',x['path'],x['bytes'],x['allocated'],x['why'],x['retain']])
 for x in keep:w.writerow(['KEEP',x['path'],x['bytes'],x['allocated'],x['why'],x['retain']])

# Disk + git usage.
ws={x['path']:x['allocated'] for x in WS}; td={x['path']:x['allocated'] for x in TMPDIR}
roots=[('/root/Workspace/WEAVE/runs','WEAVE runs; reports/cache/model outputs'),('/root/Workspace/xy/DiT/assets','DiT project data; separate workspace'),('/root/Workspace/xy/DiT/archive_experiments','DiT archived experiments; separate project'),('/root/Workspace/data/wikiart_512_raw','shared WikiArt source data'),('/root/Workspace/data/wikiart','shared WikiArt dataset'),('/root/Workspace/xy/DiT/.git','DiT Git history and objects'),('/root/Workspace/WEAVE_VAE','WEAVE VAE experiments/checkpoints'),('/root/Workspace/models','pretrained model dependencies'),('/root/Workspace/xy/moss-calli-20261104','MOSS experiment assets'),('/root/Workspace/BACKUP_v68_base','separate backup')]
dl=['# 4090 磁盘与 Git 占用','', '> 只读快照：2026-11-30 04:08 CST。Workspace NVMe 3.5 TiB，90%使用、337 GiB可用；根overlay剩余20 GiB且99%使用。不得将共享Workspace占用误认为WEAVE runs。','','## 工作盘大目录','', '| 路径 | GiB | 用途 |','|---|---:|---|']
for p,n in roots:dl.append(f'| `{p}` | {gib(ws.get(p,0))} | {n} |')
dl+=['','## /tmp 与缓存目录','', '| 路径 | GiB | 类型/动作 |','|---|---:|---|',f"| `/tmp/torchinductor_root` | {gib(td.get('/tmp/torchinductor_root',0))} | PyTorch编译缓存；当前作业可能复用，保留 |",f"| `/tmp/_diag12ch` | {gib(td.get('/tmp/_diag12ch',0))} | 历史诊断产物，尚未归属，保留 |",f"| `/tmp/smoke_unfreeze` | {gib(td.get('/tmp/smoke_unfreeze',0))} | 旧实验/调试结果，先保留 |",f"| `/tmp/_smoke_base` | {gib(td.get('/tmp/_smoke_base',0))} | 调试产物，先保留 |",f"| `/tmp/_smoke_12ch` | {gib(td.get('/tmp/_smoke_12ch',0))} | 调试产物，先保留 |",f"| `/tmp/audit_ck` | {gib(td.get('/tmp/audit_ck',0))} | checkpoint审计资产，先保留 |",f"| `/tmp/_smoke_v48c` | {gib(td.get('/tmp/_smoke_v48c',0))} | 调试产物，先保留 |",'', '`/root/.cache`约24 MiB；`/root/Workspace/models`约45.7 GiB，属于预训练模型依赖，应保留。`/tmp/pip-unpack-*`为包下载临时目录，本轮未触碰。','','## Git','', '- 本地WEAVE仓库`git count-objects -vH`：loose约100.93 MiB、pack约102.46 MiB、无garbage object；工作树包含未提交R4改动，未做GC或历史改写。', '- 4090远端WEAVE没有`.git`；它是复制/同步工作目录，Git瘦身应在真正的权威仓库处理。', '- 4090 DiT `.git`约49.1 GiB，另有447 GiB assets、91.5 GiB archive_experiments。DiT属于另一仓库且正在被客户端/任务使用；本轮只记录，不对其做GC、reset或改写。', '- 若决定缩小 Git，下一步应先审阅巨型blob的commit/branch/tag/LFS引用和独立备份，再在权威仓库另建过滤副本并按版本化流程替换远端；这次未改历史。', '', '## 清理量与远端复核','', f"先前VAE失败序列已删8个中间checkpoint，共10,711,069,360 bytes（9.98 GiB）；日志在本地临时的`earlier_cleanup.json`。", f"WEAVE本轮候选见逐文件CSV；当前计划候选{len(delete)}个，分配大小{gib(sum(x['allocated'] for x in delete))} GiB。每个候选均保留同一run终点/峰值或最后EMA与results。清理后需写明实际df变化。"]
(ROOT/'docs/1130clean/03_disk_git_cleanup.md').write_text('\n'.join(dl)+'\n',encoding='utf-8')

summary={'created':E['created'],'phase_rows':len(phases),'run_roots':len(INV['run_roots']),'cache_directories':len(CACHES),'tensor_files':len(E['binary_files']),'records':len(REC),'schemas':len(E['cache_schemas']),'delete_candidates':len(delete),'delete_allocated_bytes':sum(x['allocated'] for x in delete)}
(DATA/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
