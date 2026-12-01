import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path('G:/WEAVE')
DATA = ROOT / 'docs/1130clean/data'
TMP = ROOT / 'tmp/1130clean'
EVIDENCE = json.loads((TMP / 'weave_evidence.json').read_text(encoding='utf-8'))
INVENTORY = json.loads((TMP / 'remote_cache_inventory.json').read_text(encoding='utf-8'))
SCORE_AUDIT = json.loads((TMP / 'cache_score_audit.json').read_text(encoding='utf-8'))
FILES = EVIDENCE['binary_files']
FILE_PATHS = {row['path']: row for row in FILES}


def tree_size(prefix):
    matches = [row for row in FILES if row['path'] == prefix or row['path'].startswith(prefix + '/')]
    return sum(row['bytes'] for row in matches), sum(row['allocated'] for row in matches), len(matches)


def record(path):
    return EVIDENCE['json_records'].get(path, {})


def overview_score(path):
    score_record = record(path)
    if not score_record:
        return {}
    if 'cross600' in score_record:
        cross = score_record['cross600']
        return {key: cross[key] for key in ('n', 'csd_top1', 'dino_c', 'dino_s', 'lpips') if key in cross}
    return {key: score_record[key] for key in ('csd_top1', 'dino_c', 'dino_s', 'same150_top1', 'lpips') if key in score_record}


def add(path, category, use, mainline, action, rationale, sources=(), evidence='', related=None):
    logical, allocated, count = tree_size(path)
    return {
        'path': path,
        'bytes': logical,
        'allocated': allocated,
        'files': count,
        'category': category,
        'purpose': use,
        'mainline_dependency': mainline,
        'recommendation': action,
        'reason': rationale,
        'source_files': list(sources),
        'future_use': evidence,
        'evidence': overview_score(evidence) if evidence else {},
        'related': related or [],
        'delete_now': action.endswith('可删') or action == '可删',
    }


rows = [
    add('runs/v18/cache/ccf_pool_cache.pt', '训练数据/共享核心资产',
        '4400 train 的 z、C64、Y64、DINO16、sid/ID 与 300 holdout split；V18 builder 根据本地 train 图和冻结特征生成。',
        '是，R4 E/P、holdout、V32/V34/V35 构建均读取。', '核心保留',
        '后续特征、监督与 split 的身份锚点，删除需完整重建且会破坏旧实验数据顺序。',
        ['src/train/core/e_core.py', 'src/train/core/p_core.py', 'src/eval/holdout.py', 'exp/v32_nodino/build_cnx_assets.py']),
    add('runs/v18/cache/test750_struct_cache.pt', '评测输入缓存',
        'test750 固定源图的 C64/DINO16 结构特征，由固定 tasks750 与 V18 loader 生成。',
        '是，当前 E/P 训练与 test750 评测会读。', '核心保留',
        '冻结主评测输入；删后需要按同协议重算，不能拿 holdout 或训练特征替代。',
        ['src/train/config.py', 'src/train/core/e_core.py', 'src/train/core/p_core.py', 'src/train/core/duel.py']),
    add('runs/v18/cache/b4_ld4plus_pairs_5k.pt', '监督池/训练依赖',
        'V18 LD4+ 5000 配对监督与端点；包含 source/target 关系及教师 endpoint。',
        'R4 当前默认使用 V28 V22_clean 和 Pool C；此 V18 池不是当前 R4 必需。', '留历史实验/训练复现',
        '若不再复现 V18 的 B4/LD4+ 配方，训练层面可删；论文与方法比较仍可能需要，先保留。',
        ['exp/v18'], 'runs/v18/measured/V18_B4_LD4plus'),
    add('runs/v18/cache/pool_manifest.json', '索引/数据合同',
        'V18 配对池清单、split、源数据身份与生成配方说明。',
        '被历史 builder/evidence 使用；不在 R4 主训练数据入口中。', '核心保留',
        '很小且是 pool 的 provenance；删除后不方便解释/重建配对关系。', ['exp/v18']),
    add('runs/v19/cache/v19_foundation.pt', '训练特征缓存',
        'V19 train-only 正交纤维、画派先验和特征，给 V19 训练以及后续 teacher/诊断提供同一表示。',
        'R4 E/P 主干会加载 foundation 作为训练/诊断资产，配置明确引用。', '核心保留',
        '这是当前续跑训练输入，不因 V19 模型已旧而可删。', ['src/train/config.py', 'src/train/core/e_core.py', 'src/train/core/duel.py']),
    add('runs/v19/cache/v19_sweet_pairs_hybrid_500.pt', '历史监督池',
        'V19 hybrid 500 pairs 的目标/端点监督。',
        '未发现 R4 主线直接读取；V19 复现实验会用。', '留历史实验/训练复现',
        '可重建但需要对应 V19 教师流程；规模小，保留更划算。', ['exp/v19'], 'runs/v19/measured/V19_S2_prism1_v2'),
    add('runs/v20/cache/core_knn_bank.pt', '训练特征/几何索引',
        '4400 train 的 core indices、submode/exemplar latents、CNX tokens；V20 train-only kNN 选择。',
        '作为 V20 原始 K8 身份参照，被 V32 bank builder、V29 audit 和 R4 K8 身份审计读取。', '核心保留',
        '可重建特征不等于可重建相同 membership；用于核验 V32 core180 身份。', ['exp/v20/submode_patchswd.py', 'exp/v32_nodino/build_cnx_assets.py', 'exp/r4_recipe_tuning/continuation/assets.py']),
    add('runs/v20/cache/vivid_submode_bank.pt', '模型原型缓存',
        'V20 vivid 子模式 prototype/exemplar tokens。',
        '未见 V35/R4 直接读取；V20 旧方法复现才需要。', '可重建可删',
        '派生自 V20 train feature；没有当前运行时依赖。删前确认 V20 模型不会再被单独服务加载。', ['exp/v20'], 'runs/v20/measured/V20_D1_core_slf_hiS'),
    add('runs/v20/cache/flash_distill_pairs_core.pt', '监督池/训练依赖',
        '约 2500 条 src/sid/tid/z_star Flash student 教师监督对。',
        '无当前 R4 直接读取；V20 Flash distillation 重训会用。', '留历史实验/训练复现',
        '是唯一保存的该监督对输入，删除会要求重跑教师生成；除非确定关闭 V20 复现才考虑删。', ['exp/v20'], 'runs/v20/measured/V20_F1_prism_flash'),
    add('runs/v20/cache/t4_latents_750.pt', '固定评测 latent',
        'V22/V26 复用的 T4 750 终点 latent，与任务序列固定对齐。',
        'R4 不直接用；V22/V26 decoder 对照和复现会使用。', '留论文/历史证据',
        '小体积的固定对照输入；留住可避免重新生成导致版本/随机性变化。', ['exp/v22/run.py', 'exp/v26/gpu4090/p0_host_audit.py'], 'runs/v22/measured/T4S'),
    add('runs/v22/cache/t4_latents_750.pt', '固定评测 latent',
        'V22 自身复制/归档的 T4 750 latent。',
        'R4 不读；下游主要直接使用 V20 对应缓存。', '可删重复副本',
        '和 V20 同名缓存需核对 provenance/任务序列后再判重；当前只建议列入可删候选，不做字节相同假设。', ['exp/v22'], related=['runs/v20/cache/t4_latents_750.pt']),
    add('runs/v21/cache/v21_stiefel_ref_cache.pt', '共享特征/投影缓存',
        'train/holdout/test750 的 Q32/Y16/Y32、Stiefel basis、reference features、core-neighbor 索引。',
        '当前 R4 核心训练、评估及多个 V23–V34 builder 仍直接读取。', '核心保留',
        '体积不到 1 GiB，却能避免重算大量 ConvNeXt/VAE 投影，并维护旧实验训练 ID 对齐。', ['src/model/conditioning.py', 'src/train/core/duel.py', 'exp/v28_unified/phase2_pools.py', 'exp/r4_recipe_tuning/continuation/teacher.py']),
    add('runs/v24/cache', '历史训练输入/监督池',
        'p0 latent、V16 ConvNeXt features、M5 clean bridge pairs、reference teacher pairs。',
        '无当前 R4 直接依赖；V24 One-shot/teacher 比较会读。', '留历史实验/训练复现',
        '有教师监督 pair，不能归入普通重建缓存；若停止 V24 复现才可作为第二批清理。', ['exp/v24'], 'runs/v24/measured'),
    add('runs/v25/cache/train_latents_4400.pt', '训练输入缓存',
        'V25/one-shot 训练用 4400 latents。',
        '当前 R4 配置从 V18 CCF pool 读取，不需要此副本。', '可重建可删',
        '与 V18 train z 可派生，但对 V25 的冻结结果复现有便利价值；建议优先保留主 cache、可列低优先级删除。', ['exp/v25'], 'runs/v25/measured'),
    add('runs/v25/cache/ref_feats', '参考图特征缓存',
        '按参考图内容 key 保存 DINO/CNX/风格 encoder 特征，约 1778 个文件、2.79 GiB。',
        'R4 当前 E/P 主线不用；V25 ReferenceFeatureCache 和旧 one-shot 批量复现会读。', '可重建可删',
        '从 reference images 和固定 encoder 可以重建；体积大但作用限于 V25 reference 输入，需先确认不再跑该路线。', ['src/v25/config.py', 'src/v25/artifact_registry.py'], 'runs/v25/measured'),
    add('runs/v25/cache', '历史训练输入/教师缓存',
        'train latent、reference teacher pair 版本、上下文评测 latent、诊断 JSON。',
        '当前主线不用；V25 旧方法对照和故障分析需要。', '可删部分内容',
        '不能将目录整体删除：优先候选是可由 V18 重建的 train_latents 与可重新算的 reference feature；teacher pairs/诊断 JSON 暂留。', ['exp/v25'], 'runs/v25/measured', related=['runs/v25/cache/ref_feats']),
    add('runs/v26/cache/l1_teacher_v22dual_crossstyle.pt', '教师监督/模型输入',
        'V22Dual cross-style teacher 产出的 V26 L1 输入/目标 latent。',
        '当前 R4 不读；V26 L1 反事实/decoder 分析仍可用。', '留论文/历史证据',
        'teacher 生成成本与方法细节高于普通 feature cache，保留 source、endpoint 和 teacher lineage。', ['exp/v26/gpu4090/l1_flow_arbitrary_ref.py'], 'runs/v26/measured'),
    add('runs/v26/cache/sd0_vae_full', '预训练模型依赖',
        'SD0 VAE safetensors 与 config。',
        '当前主线使用 SD1.5 latent/S10，V26 实验/解码审计需此权重。', '保留或本地备份后再评估',
        '不是可随手丢弃的派生 cache；删除后需要重新下载同一 pretrained model。', ['exp/v26'], related=['/root/Workspace/models']),
    add('runs/v27_mainline/cache', '训练中间输入/teacher',
        'cheap anchors、dir1 teacher 终点、Part Bank。',
        'R4 当前不读；V27 Mainline 路线复现实验可能直接读。', '留历史实验/训练复现',
        'dir1 teacher 和 anchors 是蒸馏源，删除后要重跑 teacher；保留。', ['exp/v27_single/unified'], 'runs/v27_mainline/measured'),
    add('runs/v27_mainline/prism1_unified/cache', 'teacher targets',
        '23 个 teacher 条件输出切片，来自 `unified/cache.py`，被 student 训练蒸馏。',
        'R4 不读取；V27 unified 重训直接依赖。', '留历史实验/训练复现',
        '模型权重虽可重新生成，但 7500 pair 多条件 teacher cache 重算昂贵，删后无法廉价恢复。', ['exp/v27_single/unified/cache.py'], 'runs/v27_mainline/prism1_unified/results_s4000.json'),
    add('runs/v28_unified/pools/pool_A.pt', '合成教师监督池',
        '7500 source/target pair 的 hiC/mid/hiS 与 rand controls；T1/T4 teacher，包含教师筛选和补救。',
        'R4 当前不使用；V28 student 重训和方法复现会读。', '留历史实验/训练复现',
        '教师监督数据本体，生成代价高；不是能从模型 checkpoint 无损恢复的 cache。', ['exp/v28_unified/phase2_pools.py'], 'runs/v28_unified/measured'),
    add('runs/v28_unified/pools/pool_B.pt', '合成教师监督池',
        'T2 teacher 7500 source/target 监督端点。',
        'R4 当前不用；V28 Pool B 训练臂复现使用。', '留历史实验/训练复现',
        '与 Pool A 教师机制不同，不能因同形状删除。', ['exp/v28_unified/phase2_pools.py'], 'runs/v28_unified/measured'),
    add('runs/v28_unified/pools/pool_C.pt', '真实/乱配因果监督池',
        '1200 ER/Uki pair，真实 endpoint、forward teacher、shuffled 对照、Q32/CNX/Y 条件。',
        '是，R4 P-core 的监督输入。', '核心保留',
        '活动训练硬依赖；真实/乱配对比不能从普通 teacher cache 替代。', ['configs/training/p_core_r4_template.json', 'exp/r4_recipe_tuning/continuation/assets.py']),
    add('runs/v28_unified/pools/pool_V22_clean.pt', '蒸馏监督池',
        'V22 T4S 峰值端点清理后构造的 7500 hiC/hiS 训练对。',
        '是，R4 E-core 当前训练输入。', '核心保留',
        '活动训练硬依赖。', ['configs/training/e_core_r4_template.json', 'src/train/config.py']),
    add('runs/v28_unified/pools/shards_pool_A', '教师池构建分片',
        'Pool A 生成时的 24 个 shard；与聚合 Pool A 内容重复，build_pool_A 检查 shard 可续建。',
        '当前 R4 读聚合 Pool A 不读 shard；V28 中断恢复/池重建会读。', '可删候选，需保留 Pool A',
        'Pool A 已完成、recipe_hash 与 7500 rows 已存在，因此完整池可训练；删 shard 会失去增量恢复能力，省约 1.10 GiB。', ['exp/v28_unified/phase2_pools.py'], related=['runs/v28_unified/pools/pool_A.pt']),
    add('runs/v28_unified/pools/shards_pool_B', '教师池构建分片',
        'Pool B 生成中的 shard 副本。',
        '当前 R4 不读 Pool B；V28 构建恢复会读。', '可删候选，先核验 Pool B 完整性',
        '仅当聚合 Pool B 完整且通过 recipe_hash/7500 rows 验收时可删；当前 manifest 仅证实文件存在，执行前要检查 completion。', ['exp/v28_unified/phase2_pools.py'], related=['runs/v28_unified/pools/pool_B.pt']),
    add('runs/v28_unified/pools/shards_pool_C', '真实监督池构建分片',
        'Pool C 的 7 个 synthetic target shard；汇总池还含 real/forward/shuffle targets。',
        'R4 读完整 Pool C，不读 shard；V28 Pool C 重建/审计可读 shard。', '可删候选，需保留 Pool C',
        'Pool C 完整聚合 1200 行后，shard 是生成副本；删除会失去分 shard 恢复能力但不影响当前训练。', ['exp/v28_unified/t3_reverse.py'], related=['runs/v28_unified/pools/pool_C.pt']),
    add('runs/v28_unified/pools/shards_pool_V22_clean', '蒸馏池构建分片',
        'Pool V22_clean 构建过程的 24 个 shard。',
        'R4 直接读聚合 Pool V22_clean，不读 shard；V28 队列 resume 会复用。', '可删候选，需确认聚合池完成',
        '若聚合池 7500 rows/recipe_hash 验收成立，shard 不影响训练；保留能支持生成中断恢复。', ['exp/v28_unified/phase3_4_5.py'], related=['runs/v28_unified/pools/pool_V22_clean.pt']),
    add('runs/v28_unified/cache/pure_train_subschool_bank_k12.pt', '诊断/路由特征',
        '每画派 K=12 train-only 灰度/scene/Q32/VGG/CNX/Oklab/Haar 代表样本 bank。',
        'R4 默认路由不使用此 bank；V28 TTO ablation 读取。', '可重建可删',
        '由 train-only 代表样本和冻结特征提取重建，历史诊断已写 report；执行前查是否有后续 TTO 计划。', ['exp/v28_unified/tto_ablation.py'], 'runs/v28_unified/measured'),
    add('runs/v29_biglittle/cache', '特征和 latent',
        '750 E-core latents、4400×417 RGB-DINO K8 bank。',
        'R4 不用此 RGB-DINO bank；V29 training/audit 会读，不能冒充 V32 CNX bank。', '留历史实验/训练复现',
        '可重新提取但与 V32 CNX 的 417 维特征定义不同；需保留方法来源区分。', ['exp/v29_biglittle/phase0_scout.py'], 'runs/v29_biglittle/measured'),
    add('runs/v30_decoupled/cache/v30_edge_interior_cache.pt', '诊断/路由特征',
        '4400 edge-16/inside energy/subclass routing 与 Pool C 辅助响应。',
        'R4 当前数据管线不用；V30 P1/P2 训练重现使用。', '可重建可删',
        '由 V18/V21/Pool C 生成，删除后约 3 MiB 可按原始资产重建；但应保留生成脚本和 report。', ['exp/v30_decoupled/p12_train.py'], 'runs/v30_decoupled/measured'),
    add('runs/v31_editflow/cache', '监督池/空间区域特征',
        '五画派 Pool C 及 RCSM region bank，包含真实/合成监督与区域路由。',
        'R4 主线不读取；V31 编辑流重训使用。', '留历史实验/训练复现',
        'Pool C 是训练目标，RCSM bank 为条件；删除需重新做来源构建和 teacher 目标。', ['exp/v31_editflow/data_5style.py'], 'runs/v31_editflow/measured'),
    add('runs/v32_nodino/cache/cnx_stiefel_cache.pt', '主干结构特征',
        'CNX 384→32 Stiefel basis、train/holdout/test structure Q32 与审计。',
        '是，R4 训练、E/P 推理 bundle、独立 holdout/论文诊断读取。', '核心保留',
        '当前部署和质量审计依赖；可重建但会重新运行 S10/CNX 与 basis 构造。', ['exp/r4_recipe_tuning/continuation/teacher.py', 'src/eval/holdout.py', 'exp/deploy_v35/bundle.py']),
    add('runs/v32_nodino/cache/k8_cnx417_bank.pt', '主干风格路由',
        'CNX RGB mean 384 + Oklab 27 + Haar 6 的 K8 bank 和成员索引。',
        '是，R4 E/P 训练、calibration 与 inference 路由使用。', '核心保留',
        '活动模型依赖，且 membership 不能由 V20/V29 近似 bank 替代。', ['src/train/config.py', 'src/eval/calib.py', 'src/train/core/support/analytic.py']),
    add('runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt', '主干模型条件统计',
        'V32 E-Core 每画派 raw feature mean/std/priors 条件统计。',
        '是，E-Core R4/E 推理 checkpoint warm-start/condition 会使用。', '核心保留',
        'E 模型 conditioning 的配套统计量，不能仅保留权重。', ['src/train/config.py', 'exp/v35_final/common.py']),
    add('runs/v33_semantic_control/cache', '消融特征缓存',
        'routing/energy、Q64+hi32 和 perturbation targets；各自对应 P1/P2 消融。',
        'R4 不用；V33 诊断复现会用。', '可重建可删',
        '已有每臂 arm_report 与 measured，属于训练派生数据；可用 V18/V21/CNX 重新构造。', ['exp/v33_semantic_control/assets.py'], 'runs/v33_semantic_control/measured'),
    add('runs/v34_frontier/cache/v34_analytic_priors.pt', '主线先验条件',
        'E/P analytic class priors，基于 train latent/style 与结构特征拟合。',
        '是，R4 conditioning、P-Core evaluation/inference 读取。', '核心保留',
        '当前活动训练和推理硬依赖。', ['exp/r4_recipe_tuning/conditioning.py', 'exp/r4_recipe_tuning/continuation/assets.py']),
    add('runs/v34_frontier/cache/v34_style_instances.pt', '主线实例特征 bank',
        '4400×417 CNX route features + 684D texture instances、KNN8/style representatives。',
        'R4 检查/条件构造与后续 P-Core builder 仍可能读取；实际 R4 config 也包含 v34 cache 根。', '先保留，运行结束复核引用',
        '与当前 44M P-Core 的构建和路线 audit 相连；确认 bundle、checkpoint 已自包含且无 builder 再读取后，可删重建副本。', ['src/train/core/p_core.py', 'exp/r4_recipe_tuning/continuation/assets.py']),
    add('runs/v35_final/cache/content_ablation_reps.pt', '论文消融输入',
        '共享主干内容条件/代表画作固定特征。',
        '当前 R4 训练不读；V35 content ablation 报告复现读取。', '可重建可删',
        '不进入 deploy inference，train-only reps 可以重算；若需完整复现实验，先备份到小型 archive。', ['exp/v35_final'], 'runs/v35_final/measured'),
    add('runs/v35_final/p2/cached_latents', '固定 decoder 对照 latent',
        'E/P s075/s085/s100/s150 的相同 750 latent，排除模型/decoder比较中的采样变量。',
        '当前推理不读；V35 decoder audit 和 V36 诊断脚本会读。', '留论文/历史证据',
        '很小的成对对照输入，删除会失去同 latent decoder 复核能力。', ['exp/v35_final/p0_p2_evals.py', 'exp/v36_art_foundation/diag_v36.py'], 'runs/v35_final/measured'),
    add('runs/v35_final/p9/cached_p8_latents', '固定反事实 latent',
        'P8 E+A3/P-Core/wrong target latent，供 P9 同 latent decoder 与错误目标审计。',
        '当前推理不读；paper evidence/N1 audit 可能复用。', '留论文/历史证据',
        'wrong-target 条件和 decoder 对比是因果证据，不按普通临时 latent 删除。', ['exp/v35_final/p9_paper_audit.py', 'exp/paper_evidence/n1_reconstruct.py'], 'runs/v35_final/measured'),
    add('runs/v9_local_4070/cache/n2c_z.pt', '历史模型输入 latent',
        'V9 N2C 750 task 输入 latent。',
        'R4 不用；V9 基线复现才需要。', '留基线或备份',
        '保留为历史基线资产；若本地/其他机器有确认过的同协议副本，可列入后续备份再删。', ['exp/v9_local_4070'], 'docs/performance/metrics.csv'),
    add('runs/v6_r2/cache/tasks750_source_features.pt', '历史评测特征',
        'V6-R2 tasks750 source referee features。',
        'R4 不用；早期 V6 重算指标可能用。', '可删或冷备份',
        '只依赖固定任务/裁判权重可重建，路线历史封存；先确认论文不再需要该旧裁判版本。', ['docs/archive/historical/v6'], 'docs/performance/metrics.csv'),
    add('runs/v6/cache/canonicalizer_stats.pt', '历史预处理统计',
        'V6 canonicalizer preprocessing mean/std/统计参数。',
        'R4 不用；V6 旧模型推理/复现需要。', '可冷备份后删',
        '体积小但和旧评测预处理绑定；若删除则旧模型复现口径改变。', ['docs/archive/historical/v6']),
    add('runs/v23/cache', '历史训练 pairs/latent',
        '1000 cross training pairs 和 PRISM-1 z_A 输入缓存。',
        'R4 不用；V23 reference/attention 对照复现会读。', '留历史实验/训练复现',
        'pairs 与模型输入绑定，删除会重跑数据构建；先留存。', ['exp/v23'], 'runs/v23/measured'),
    add('runs/v27/cache', '历史方法资产',
        'One-shot holdout/gallery 用训练数据与模型中间资产。',
        'R4 不用；V27 One-shot/ICME 基线可用。', '留历史实验/训练复现',
        '不是当前统一学生 raw cache；保持历史输入与报告关联。', ['exp/v27'], 'runs/v27/measured'),
]

# Raw outputs: record a row for every directory and connect it to measured evidence.
score_rows = {row['path']: row for row in SCORE_AUDIT['directories']}
for inv in INVENTORY:
    relative = 'runs/' + inv['path']
    if '/raw/' not in '/' + relative + '/':
        continue
    score_row = score_rows.get(relative, {})
    scores = score_row.get('scores', [])
    unique_sizes = Counter(item.get('n_total') for item in scores)
    result_files = sorted({item['path'] for item in scores})
    if relative.startswith('runs/r4_recipe_tuning/'):
        action, mainline, why = '活动保护', '是，正在运行的 R4 train/eval 输出。', '不能在续跑过程中清理；待该运行结束后按 objective/checkpoint/log 一起封存。'
    elif relative.startswith('runs/sparse16_cleave_16h/'):
        action, mainline, why = '可清理候选，指标完整；先留 CSV/图册', '不是训练依赖；是 166 臂矩阵最终结果来源。', '每个 arm 已有 750-task measured JSON。确认 raw 对后续图像查看不再需要且 measured JSON/汇总完成备份后，可从 4090 删除。'
    elif relative.startswith('runs/v35_final/raw/'):
        arm = relative.rsplit('/', 1)[-1]
        if arm.startswith(('P8_CLEAVE_Final', 'P9B_', 'P7_')):
            action, mainline, why = '核心结果留存，部分可冷备份后删', 'P8/P9 或 E/P 系统比较属于当前正式交付/论文与运行基线。', 'P8/P9 chosen/wrong-target 和 P7 终点用于最终因果/系统结论；不得按全目录清理。'
        else:
            action, mainline, why = '逐臂复核后可删/冷备份', '已完成阶段结果；部署推理用 checkpoint，不会读取此 raw。', '本次通常配有 750-task measured JSON；raw RGB+latent 可由保留 checkpoint 再生成。Selected P8/P9、wrong-target/counterfactual、decoder对照及报告例图应留存；普通扫参点可转存评分后删除。'
    else:
        action, mainline, why = '逐臂复核后可删/冷备份', '历史离线实验结果，不是当前推理训练必需。', '有 750-task measured summary/eval 与训练权重；保留 measured 报告、manifest/meta 后，raw 图和 z_final 可从 checkpoint 重生。代表模型、关键反例、paired/intervention 和后续脚本引用的 raw 应留存；普通扫参输出可以释放。'
    if not scores:
        action, mainline, why = '暂缓删除，缺 measured 证据', '未确认', '当前检查未匹配到完整分数目录；须找对应summary、检查臂名称/目录映射并补上评测证据。'
    elif unique_sizes.get(750) and not unique_sizes.get(300):
        size_note = '测量覆盖 750 任务（Cross600+Same150）。'
    elif unique_sizes.get(300):
        size_note = '测量覆盖 300 calibration tasks，不是 test750；不能当成正式测试结果。'
    else:
        size_note = '测量覆盖情况请复核。'
    base = relative.split('/raw/')[0]
    arm = relative.rsplit('/', 1)[-1]
    rows.append({
        'path': relative,
        'bytes': inv['allocated'],
        'allocated': inv['allocated'],
        'files': len(inv['files']),
        'category': '模型输出 raw (RGB + z_final)',
        'purpose': f'{arm} 的生成图、z_final、task metadata；RawWriter/S10 生成。',
        'mainline_dependency': mainline,
        'recommendation': action,
        'reason': f'{why} {size_note}',
        'source_files': [f'{base}/raw writer', 'src/eval/measure.py'],
        'future_use': '; '.join(result_files),
        'evidence': [{'n_total': item.get('n_total'), 'n_cross': item.get('n_cross'), 'n_same': item.get('n_same'),
                      'summary_path': item.get('path'),
                      'cross600': item.get('cross600', {}).get('means', item.get('cross600', {})),
                      'same150': item.get('same150', {}).get('means', item.get('same150', {}))}
                     for item in scores],
        'related': [f'{base}/measured/{arm}'],
        'delete_now': False,
    })

# V35 output includes current finalists and paper controls. Keep known evidence
# families in the current repository, and mark only sweep/decoder-side families
# as candidates pending report/image dependency review.
for row in rows:
    path = row['path']
    if not path.startswith('runs/v35_final/raw/'):
        continue
    arm = path.rsplit('/', 1)[-1]
    if arm.startswith(('P8_CLEAVE_Final', 'P9B_', 'P7_', 'P6_', 'P5_')):
        row['recommendation'] = '留主模型/系统因果/校准证据'
        row['reason'] = '正式交付、训练时长曲线、calibration 或 P8/P9 wrong-target/decoder 因果对照；当前报告或部署证据引用该 arm。'
    elif '_D0_sdvae' in arm or '_D1_wikiart_ft' in arm or '_D2_s10b' in arm:
        row['recommendation'] = '留解码器因果对照，汇总可冷备份'
        row['reason'] = '同 latent 多 decoder 对照用于审稿/解码器负迁移分析；不能只保留最终质量模型。'
    elif arm.startswith(('P2_', 'P9_', 'P3_', 'P4_', 'P0_')):
        row['recommendation'] = '逐臂复核后可删/冷备份'
        row['reason'] = '已测 750 任务的非 selected 消融输出；保留 measured、meta 和用于论文展示的代表图后，普通 sweep raw 可从 4090 删除。若此臂是 report 指定对照则改列留存。'

# Active R4 experiment outputs are protected even though the score audit found summaries.
for row in rows:
    if row['path'].startswith('runs/r4_recipe_tuning/'):
        row['recommendation'] = '活动保护，整轮结束后审计'
        row['mainline_dependency'] = '活动 R4 实验的对照、原始输出或续跑数据。'
        row['reason'] = 'R4 队列仍运行；完成、落盘、结果审计和 checkpoint 交接前不可纳入清理。'

# Separate calibration/holdout/measured from regenerable raw. Never batch-delete these with raw.
for path, category, use, recommendation, reason, source in [
    ('runs/v35_final/calib', '参数校准证据', 'P6 train_calib_300 的 raw/latent/measured；用于 ws/wc/dtau/steps 选择。', '保留并可备份', '参数选择 evidence；不是 test750，删除后无法审计调参是否泄漏。', 'src/eval/calib.py'),
    ('runs/v34_frontier/holdout', '独立 holdout 证据', '150 holdout source × 5 target task spec、生成输出和 measured。', '保留并可备份', '独立作品级泛化证据，不能由 test750 raw 替代。', 'src/eval/holdout.py'),
    ('runs/v35_final/holdout', '独立 holdout 证据', 'V35 final/seed2 holdout spec、RGB/latent/measured。', '保留并可备份', '独立泛化和 seed 证据；不得作为普通 raw 清理。', 'src/eval/holdout.py'),
    ('runs/v29_biglittle/measured', '评分/裁判 features', '每 arm 的 referee features、逐任务 eval 与 Cross600/Same150 summary。', '核心结果保留，可冷备份', '数字表和逐任务分数比 raw 小很多；删 raw 前应先留全。', 'src/eval/measure.py'),
    ('runs/v35_final/measured', '评分/裁判 features', 'V35 各 arm measured scores、per-task features 与汇总。', '核心结果保留，可冷备份', '正式主表、CSLS/CI 与配对诊断数据。', 'src/eval/measure.py'),
    ('runs/v34_frontier/measured', '评分/裁判 features', 'V34 A3/Pareto arms 的 measured outputs。', '核心结果保留，可冷备份', '容量/Pareto 主结论依赖该数据。', 'src/eval/measure.py'),
]:
    logical, allocated, count = tree_size(path)
    rows.append({'path': path, 'bytes': logical, 'allocated': allocated, 'files': count,
                 'category': category, 'purpose': use, 'mainline_dependency': '运行时非必需；审计/报告必需。',
                 'recommendation': recommendation, 'reason': reason, 'source_files': [source],
                 'future_use': '', 'evidence': {}, 'related': [], 'delete_now': False})

# Cache families with homogeneous item schemas: label every measured item, not just its parent.
for directory, category, purpose, mainline, action, reason, source, evidence in [
    ('runs/v25/cache/ref_feats', '参考图特征缓存', '每个 ref_<key>.pt 为一张 reference image 的 DINO/CNX/reference encoder tokens/palette。', 'V25 one-shot 批量推理读取；R4 不读。', '可重建可删，候选 2.79 GiB', '原图+固定 encoder 可重建；先确认 V25 复现关闭并保留 registry/config。', 'src/v25/artifact_registry.py', 'runs/v25/measured'),
    ('runs/v26/cache/sd0_vae_full', '预训练模型依赖', 'diffusion_pytorch_model.safetensors 和 config.json，为 SD0 VAE。', '仅 V26 使用；R4 latent 训练不依赖。', '本地备份后可从 4090 删除', '权重可从固定上游重新下载，但曾发生模型资产被误删；执行前必须确认本地可加载备份。', 'exp/v26', ''),
]:
    logical, allocated, count = tree_size(directory)
    names = sorted({path.rsplit('/', 1)[-1] for path in FILE_PATHS if path.startswith(directory + '/')})
    for name in names:
        full = f'{directory}/{name}'
        entry = FILE_PATHS.get(full)
        if entry is None:
            continue
        rows.append({'path': full, 'bytes': entry['bytes'], 'allocated': entry['allocated'], 'files': 1,
                     'category': category, 'purpose': purpose, 'mainline_dependency': mainline,
                     'recommendation': action, 'reason': reason, 'source_files': [source],
                     'future_use': evidence, 'evidence': {}, 'related': [], 'delete_now': False})

# Expand cache/pool/latent directory rows to exact files so the CSV answers
# what each physical cache file is and prevents accidental parent-directory deletion.
expanded = []
for row in rows:
    path = row['path']
    children = [entry for entry in FILES if entry['path'].startswith(path + '/')]
    if not children or '/raw/' in path:
        expanded.append(row)
        continue
    if row['category'].startswith('模型输出 raw'):
        expanded.append(row)
        continue
    expanded.append({**row, 'path': path, 'entry_type': 'directory_summary', 'delete_now': False})
    for entry in children:
        child_path = entry['path']
        if row['category'] in {'参考图特征缓存'} or path.endswith('/ref_feats'):
            purpose = f"参考图特征文件 {entry['path'].rsplit('/',1)[-1]}；由 V25 reference feature encoder 按 reference key 缓存。"
            recommendation = '可重建可删，属于 V25 reference cache'
            reason = '可由原 reference image 与固定 encoder 重建；V25 reference 输入；当前 R4 不读。先确认无 V25 重跑计划。'
            category = '参考图特征缓存'
            mainline = 'V25 one-shot 使用；R4 不读取。'
        elif path == 'runs/v25/cache':
            name = child_path.rsplit('/', 1)[-1]
            if name == 'train_latents_4400.pt':
                category, purpose, recommendation, reason, mainline = ('训练输入缓存', '4400 train 的 V25 scaled latent。', '可重建可删', '可从 V18 CCF train z 重建；仅供旧 V25 trainer 使用。', 'R4 直接使用 V18 train z，不读取该副本。')
            elif 'diag' in name or name.endswith('.json'):
                category, purpose, recommendation, reason, mainline = ('诊断记录', f'{name}：reference teacher/features 的诊断配置或结果摘要。', '可备份后删', '文本记录体积小；若已合入报告可以归档，避免和大 tensor 一刀切。', '不供 R4 主线训练读取。')
            elif 'ctx750' in name:
                category, purpose, recommendation, reason, mainline = ('固定评测 latent', f'{name}：Context/750 任务输入或 anchor latent。', '留论文/历史证据', '与 Context/anchor 实验任务固定对应；保留历史比较输入。', 'R4 不读取。')
            else:
                category, purpose, recommendation, reason, mainline = ('教师监督池', f'{name}：V25 reference teacher pair/endpoint 监督版本。', '留历史实验/训练复现', '教师监督不可从 student checkpoint 无损恢复；若关闭 V25 重训，后续可移到冷备份。', 'R4 不读取。')
        elif path == 'runs/v24/cache':
            name = child_path.rsplit('/', 1)[-1]
            category = '历史训练输入/监督池'
            purpose = f'{name}：V24 输入 latent、teacher pairs 或结构 feature。'
            recommendation = '留历史实验/训练复现' if ('pair' in name or 'bridge' in name) else '可重建可删'
            reason = 'V24 one-shot/teacher 对照资产；非当前 R4 主线。teacher pair 保留；可由固定任务重算的普通输入 cache 可在确认无复现计划后删除。'
            mainline = 'R4 不读取；V24 复现才读取。'
        elif path == 'runs/v28_unified/pools/shards_pool_B':
            category = 'Pool B 构建分片'
            purpose = f'{entry["path"].rsplit("/",1)[-1]}：Pool B 的 teacher endpoint shard。'
            recommendation = 'Pool B 聚合文件确认完整后可删 shard'
            reason = '当前训练读 pool_B.pt；保留 shard 只用于池构建断点续跑。'
            mainline = 'R4 不读；V28 Pool B 复现构建可能读。'
        elif 'shards_pool_' in path:
            pool_name = path.rsplit('shards_pool_', 1)[-1]
            category = '训练池构建分片'
            purpose = f'{entry["path"].rsplit("/",1)[-1]}：Pool {pool_name} 的生成 shard。'
            recommendation = '聚合池验收通过后可删 shard'
            reason = f'R4/训练读取聚合池文件，shard 仅供 Pool {pool_name} 生成恢复；删前确认完整聚合池 rows 和 recipe_hash。'
            mainline = 'R4 读取聚合池，不直接读 shard。'
        elif path == 'runs/v32_nodino/cache':
            category = '活动主干 CNX cache'
            purpose = f'{entry["path"].rsplit("/",1)[-1]}：V32 CNX feature/bank/conditioning statistics。'
            recommendation = '核心保留'
            reason = 'R4 train/eval/inference 或当前模型 conditioning 会读取。'
            mainline = '是，R4 活动主线依赖。'
        elif path == 'runs/v34_frontier/cache':
            name = child_path.rsplit('/', 1)[-1]
            category = '活动主干 P-core 条件资产'
            purpose = f'{name}：V34 train-only instance feature bank 或 analytic prior。'
            recommendation = '核心保留' if 'prior' in name else '运行结束复核引用后可删'
            reason = 'analytic priors 当前由 R4 conditioning 使用；style instances 是训练/构建和 K8 identity 审计输入，须检查 checkpoint 是否已自包含后再判。'
            mainline = 'R4 活动配置声明读取 v34_frontier/cache。'
        else:
            category = row['category']
            purpose = f'{entry["path"].rsplit("/",1)[-1]}：{row["purpose"]}'
            recommendation = row['recommendation']
            reason = row['reason']
            mainline = row['mainline_dependency']
        exact = FILE_PATHS[child_path]
        expanded.append({'path': child_path, 'entry_type': 'file', 'bytes': entry['bytes'], 'allocated': entry['allocated'],
                         'mtime': exact['mtime'], 'inode': exact['inode'], 'nlink': exact['nlink'], 'files': 1,
                         'category': category, 'purpose': purpose, 'mainline_dependency': mainline,
                         'recommendation': recommendation, 'reason': reason, 'source_files': row['source_files'],
                         'future_use': row['future_use'], 'evidence': row['evidence'], 'related': row['related'],
                         'delete_now': False})
rows = expanded

for row in rows:
    if row.get('entry_type') == 'file':
        continue
    row['entry_type'] = 'directory_summary' if any(path.startswith(row['path'] + '/') for path in FILE_PATHS) else 'file'
    if row['entry_type'] == 'file' and row['path'] in FILE_PATHS:
        row.update({key: FILE_PATHS[row['path']][key] for key in ('mtime', 'inode', 'nlink')})
    row.setdefault('delete_now', False)
    row.setdefault('candidate_for_later', row['recommendation'].startswith(('可', '逐臂', '留')))

rows.sort(key=lambda row: (row['path'], row.get('entry_type', '')))
plan = {
    'observed_utc': SCORE_AUDIT['observed_utc'],
    'status': 'PROPOSED_ONLY_NOT_EXECUTED',
    'hashing_used': False,
    'execute_file_paths': [],
    'execution_gate': 'Only exact file paths in execute_file_paths may be unlinked. Directories and recursive deletion are unsupported. Set status to APPROVED_FOR_EXECUTION only after final review.',
    'summary': {
        'directory_and_file_rows': len(rows),
        'directory_summary_rows': sum(row['entry_type'] == 'directory_summary' for row in rows),
        'exact_file_rows': sum(row['entry_type'] == 'file' for row in rows),
        'distinct_cache_raw_evidence_files': len(FILES),
        'delete_now_allocated_bytes': 0,
        'raw_directories': sum('/raw/' in row['path'] for row in rows),
        'raw_directories_with_scored_manifest': sum('/raw/' in row['path'] and bool(row['future_use']) for row in rows),
        'raw_files_deleted': 0,
        'cache_files_deleted': 0,
    },
    'categories': {
        'core_keep': '当前 R4 train/eval/inference 或正式 holdout/校准直接依赖',
        'historical_keep': '旧配方、teacher supervision、不同实验臂不可替代的复现资产',
        'rebuildable_delete_candidate': '已完成实验；可从保留 checkpoint/原图/固定 encoder 重建；删除需保留评分和 provenance',
        'backup_then_delete': '可从明确来源重新获得，但先验证本地或离线备份真实可读',
        'defer': '评分覆盖、完整性或未来引用未确认，不列入第一批清理',
    },
    'directories': rows,
}
for row in rows:
    if row.get('delete_now'):
        plan['summary']['delete_now_allocated_bytes'] += row['allocated']
(DATA / 'cache_cleanup_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
with (DATA / 'cache_disposition.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=['path','entry_type','bytes','allocated','mtime','inode','nlink','files','category','purpose','mainline_dependency',
                                                'recommendation','reason','source_files','future_use','evidence','related','delete_now','candidate_for_later'])
    writer.writeheader()
    for row in rows:
        item = dict(row)
        for key in ('source_files','evidence','related'):
            item[key] = json.dumps(item[key], ensure_ascii=False, sort_keys=True)
        writer.writerow(item)

print(json.dumps(plan['summary'], ensure_ascii=False, indent=2))
