# 3090 S4 Wave2 阶段进度

2026-12-12 07:40 +0800 起，根据用户更正，主线从4090 WEAVE P-Core 条件对齐切换为3090 DiT/S4 Wave2。原4090 P11和推理搜索证据保留。P12仅有一个字段未记录的200步运行及几个失败/检查尝试，没有有效K1训练臂；P13未启动，不据此解释WEAVE实验。

## 3090阶段现场与冻结边界

- 目标机为RTX3090。S4 Gradio服务PID 664632、7860端口持续在线，三臂训练和Fsoft探针均未改服务或权重。
- Wave2只做共享训练表`source_group`拆分中的M_img/M_T/M_full分类器对照。几何cache身份为124,486行、全部valid、0 rejected，cache合同位于`runs/kg_s4_agile/cache/geometry_structure_v2/metadata.json`。
- 三臂同五通道stem及CNN trunk，每臂4,991,775参数，batch64、seed90、AdamW、20 epoch上限、patience5。活跃任务过滤排除单作者怀素草书，共7 writer slots、楷/行两类；train113,480行、val8,564行、1354个同字同书体验证组。
- 3090 venv缺PyArrow，安装`pyarrow 26.0.1`后单臂CPU smoke通过。三臂显存峰值约3.36GiB + 服务驻留5.57GiB，实际nvidia-smi总用显存约9.0GiB，训练稳态GPU 65–83%、功率约309–322W。

## Wave1阶段探测

- Fsoft v2完成5/5 cache epoch，step10,906，末loss约.05319；已有验证面板与manifest。
- B分支两样本尸检未见空背景patch；旧B配对分数约.4821，原因仍只限当前实现未通过，不能推广到所有geometry-B设计。
- C2旧T的74.53%数字已撤回，因把同一图target/rival logit当成跨图2AFC。修正后C2 T为53.21%（46,444 reused decisions），只作开发诊断。
- Field-FM F0/F1均完成10k，平衡12样本panel上未见稳定细笔优势，F1墨率较F0约+.0745。Wave3后续30k F1扩展不放行。
- S4 STD审计：磁盘serving PNG为黑底白墨，模型输入将其除255、输入墨=1/底=0；UI输出仍合成米白纸面深色笔迹。不要反转在线模型输入。审计见`docs/experiments/DIТ_STD_POLARITY_AUDIT_20261212.md`，提交f378f004。

## 三臂结果

| Arm | Epoch/step | Best val loss | Best-loss 2AFC | Peak 2AFC | 样本重抽2AFC |
|---|---:|---:|---:|---:|---:|
| M_img | 8 / 19,503 | .5147 | .8918（epoch2） | .8932（epoch7） | .8901 |
| M_T | 12 / 21,276 | .5928 | .7443（epoch6） | .8465（epoch10） | .7959 |
| M_full | 13 / 23,049 | .5020 | .8771（epoch7） | .8905（epoch11） | .8989 |

三臂都按validation loss patience5早停，生成器验收标志均为false。最佳loss checkpoint上M_img比M_full配对2AFC高1.47个百分点；峰值挑选来自同一开发验证集，二者均不构成独立泛化提升。per-script判决数不平衡（行书4590，楷书41854），来源作品组隔离但无作者隔离。

冻结embedding的train-centroid nearest-cosine字符探针共1351类、8560/8564验证样本可评估，macro script top1为M_img .7159、M_T .7615、M_full .7612。说明三种表示均保留较强字符身份信息；这是同源验证集上的诊断，不是独立反泄漏准入测试。

Fsoft复用12张pair110已存图做输入梯度探针：输出有限，输入梯度均值绝对值3.02e-5；但skeleton输出视觉上极稀疏，未重建可用骨架。没有保留t=.3一步图，故不是提案的完整16样本检查。拼图在`runs/kg_s4_agile_review/pair110_fsoft_4column.png`。

## 4090 原计划回查\n\n有效P12现为`P12_dc30_k1_20261212k`，正式run于2026-12-12 11:01 +0800启动。配方明确drop=.30、实例/K1=50/50、A0、SWD-on、paired RNG、batch64/micro32；step-0沿用P00共享初始化。100步隔离K1 smoke通过，稳态约.457秒/更新、峰值19.291GiB。正式臂当前step3100/3500，.447秒/更新、峰值19.291GiB，GPU约100%/23.0GiB/370W，仍RUNNING。\n\n旧`P12_dc30_k1_20261212a`仅step200且有效request虽声明K1，但snapshot训练adapter没把K1字段送入核心recipe，不能算有效K1暴露；e/f因API不兼容失败；z为未启动的check尝试。所有错误尝试保留。P13尚未启动，优先级低于P12及最后的质量验证。\n\n## 结果边界、Wave3决策和资产

- 3090项目报告：`docs/experiments/S4_WAVE2_SINGLE_TRUNK_RESULTS_20261212.md`，提交e74141a1、后补6f29d5ad与39aa808f。
- 实现修复：`34d1eac3`修正FP32 model与配对评估输入device/dtype；三臂从精确优化器/RNG checkpoint恢复后完成。报告精确限定了跨作者2AFC与重复验证图像边界。
- checkpoint/配置/results身份：远端`runs/kg_s4_agile/single_trunk/checkpoint_sha256.json`；best M_img SHA `92156ff554303154c96e76a6b5ebcd07b24ae0710dca092cb3b3deadfc638fc2`，M_T `668d8b3519b09fd4b531114dbff58bf2090549bc4074300197c103b77ae2153a`，M_full `7fc7689e384bf6c3df8ad5b4b512424559893e7ff78437a3b614e36a962ce95f`。
- Wave3的预注册准入条件是稳定2AFC≥75%且明确胜过M_img。M_T最佳loss下不到该线；M_full虽超过75%，最佳loss下仍比M_img低，最高epoch分数又来自反复筛选的同一验证集，故没有稳定优胜证据。字符身份探针也未解风险。**不启动Wave3的S4/G3 5k或其后30k**。
- 当前3090计算任务均结束，nvidia-smi为0% GPU、约5.6GiB显存、约25W；只有PID664632的原Gradio服务驻留。工作区原有其他改动未经处理，实验日志和失败前checkpoint均保留。


