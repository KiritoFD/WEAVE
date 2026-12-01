# CLEAVE R5.1-Scratch｜完整训练配方搜索与实现纠正

**执行规范 · 单张 RTX 4090 · 16 GPU·h · seed=42 · R5.1 最终审查稿**  
版本依据：`KiritoFD/WEAVE@14f6251157be84ad12de2d5a42e02d789faf5d30`，V35 Final、V34 C2/V32 E 训练配方审计、R4.1 2026-11-30 完整结果报告，以及本轮两次合作者审查。本文是新实验的实施设计，不是已执行结果。

> 2026-12-01归档边界：保留本审查稿作为原始研究设计，不把后续JSON实现的预算、禁用臂和用户决策倒写进原计划。实际采用配置与已知smoke范围见[R5 JSON入口说明](docs/system/optimization/training/R5_JSON.md)；本文不代表4090当前队列或正式实验完成状态。

---

## 0. 执行摘要：这轮到底做什么

**目标：在完整训练周期内寻找能够实际超越 V35 Final 的 E-Core / P-Core 训练配方，同时检验 P-Core 两个已确定的监督分配偏差和训练周期是否改变最终前沿。**

- P-Core：44,540,532 参数，8 个完整训练候选（7 个核心 + 1 个追加），每个 3500 optimizer updates、batch 128。
- E-Core：11,131,268 参数，7 个完整训练候选（6 个核心 + 1 个追加），每个 2800 G optimizer updates、batch 96；判别器也从随机初始化开始。
- 所有训练臂使用 seed=42，同核共享随机 step0 初始化、训练样本/噪声/条件随机流。冻结既有教师池和数据资产，不重生成整套上游教师。
- 核心目标 13 次完整训练；预算允许则完成 15 次。每次训练同时扫描多 EMA，所有影子权重落盘；两级筛选、三级确认，所有正式质量评测均完整 test750。
- 首先完成 P00/P01/P02/P03 的 2×2 析因；其后才选择目标配方并调 LR、Muon 等。E 的 G/D 博弈从第一步重建。
- 当前正式模型始终是 **V35 Final**。新控制组 P00/E00 是 seed42 的原配方复现；不是 V35 原权重本身。两者都必须保留为对照。
- 硬性禁止：加载已训练 E/P EMA/online 作为候选初始化；从 R4 续训结果推断完整配方；缩成 400–600 步以凑实验数量；提前按质量淘汰正常训练臂；跨实验续训；用小评测集替代正式 test750；暗改架构、池、解码器和推理调度。

**R4 归档为 post-training sensitivity。** R4 的 339 份完整 test750 结果仍可用于研究已训练模型的局部扰动，以及估算训练/评测成本；它们不是从头训练的超参数消融证据。不要再将低 LR 热启动、Zero-LR Burn-In、Tail-SWA 作为本轮正式训练步骤。

### 0.1 本轮优先级

| 优先级 | 问题 | 实验 | 要解决什么 |
|---|---|---|---|
| S | P 的 Y16 分母与 First6 偏置 | P00–P03 | 两个改变的主效应与交互，是否实际影响质量 |
| S | P 峰值 LR、优化器 | P04–P06 | 完整 FM 表示学习的优化轨迹，而非局部微调 |
| S | E 的 G/D LR、动量、优化器 | E00–E05 | 单步编辑能力如何形成；对抗训练是否达到更好的平衡 |
| S | 从头训练周期 | P00→P5000；E00→E4000 | 在完整余弦调度下评估 2500/3500/5000 与 2000/2800/4000 的训练周期 |
| S | EMA 时间尺度与早期权重残留 | 全部臂 | 固定衰减、预热衰减、online 的真实差异 |
| A | P 纹理监督强度 / E 风格感知监督 | P07 / E06；排在训练周期后 | 在干净配方上直接提高风格表达，保留单变量可解释性 |
| B | β2、WD、进一步联合搜索、seed43 | 下一轮或真实余量 | 不挤占主矩阵、训练周期与完整评价 |

---

## 1. 正式基线、训练配方与锁定资产

### 1.1 论文基线是 V35 Final，不是单独的 V32/V34

| 组件 | V35 现役资产 |
|---|---|
| E | `runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt`；11.13M；step2800 EMA |
| P | `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt`；44.54M；step3500 EMA |
| Encoder | `runs/a0/a0_encoder_only.pt`，艺术数据微调 A0 |
| Decoder | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt`，S10B，PQC 一次 |
| Conditioning | 冻结 ConvNeXt-Tiny Stage-3、Stiefel Q32、E 5×417 stats、P K8 bank、亮度/色度先验 |
| A3 | `alpha_y=1, alpha_c=1`；低频 Gaussian 19×19, sigma=4.5；不参与 C2 训练 |
| P 推理 | P8 最终 `ws_mul=1, wc_mul=1.2, dtau0=-.05, steps=6`；保留完整各旋钮调度，不能只凭这几个值重写 solver |
| E 推理 | 原生 E-only，不经过 A3；P 路径中的 E draft λ 由 P8 调度确定 |
| 测试 | canonical test750：Cross600 + Same150，150 个源图簇 × 5 个目标；不绕过 Same150 |

来源：[P8 锁定报告](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/archive/historical/v35/data/p8_final_report.json)、[论文绘图数据](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance/protocol_comparison/comparison.json)、[系统复现章](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/03_SYSTEM_AND_REPRODUCTION.md)。V35 使用来自 V32/V34 的权重，和早期独立评测的性能不能混为一谈。

用于量级核验的 V35 Cross600 历史聚合（C/S/Top-1）：

| 路径 | 旋钮 | C | S | Top-1 |
|---|---:|---:|---:|---:|
| E | .50 | .8141 | .4210 | 31.67% |
| E | .60 | .7780 | .4408 | 38.67% |
| E | .75 | .7204 | .4671 | 45.33% |
| E | 1.00 | .5675 | .5077 | 66.83% |
| P | .60 | .7813 | .4636 | 38.83% |
| P | .72 | .7133 | .5002 | 51.33% |
| P | .85 | .6514 | .5261 | 57.83% |
| P | 1.00 | .5502 | .5597 | 69.67% |
| P | 1.25 | .4678 | .5749 | 80.83% |
| P | 1.50 | .3435 | .5919 | 91.17% |

正式比较使用逐任务原始行和新评测环境的原权重复测；R4 原权重 s1.50 复测为 91.00%，小差异不应通过手工替换均值消除。若源图预处理、评测 seed、precision、decoder、特征权重或任务合同不同，重新同路径评测 V35，不能把旧行和新行直接配对。

### 1.2 E-Core 原版配方（E00）

依据：[01_E_CORE.md §5–7](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/01_E_CORE.md#L111-L259)。该章为仓库中既有源码与实际 checkpoint 的审计记录。原始 `exp/v32_nodino/train_ecore_nodino.py` 在所核查 Git 提交中未跟踪（API 404），启动前必须从原训练节点恢复，逐项核验，不能按本文摘要重造未知实现。

| 参数 | E00 |
|---|---|
| 模型 | `build_student_model("unet", 417)`，UnifiedHybridUNet；宽度 128/192/288，cond_dim=192；末层残差卷积零初始化 |
| 初始化 | G 新建；D 六个 projection heads 新建；冻结特征 trunk 不从随机初始化 |
| G 优化器 | AdamW，peak LR 4.5e-4，betas=(.5,.99)，WD=1.5e-4 |
| D 优化器 | AdamW，peak LR 2e-4，betas=(.5,.99)，WD=1e-4 |
| LR | 150 步线性 warmup；之后 cosine 降至峰值的 .08；G/D 共用倍率 |
| Clip | G 1.5，D 2.0 |
| Train | 2800 G updates；96 样本/update；micro32×3；每步 pixel micro=4 |
| EMA 原版 | beta=.994，每次 G optimizer update 后更新，初始复制 G 的 step0 权重 |
| 精度 | 主训练按原实现 float32，TF32/cuDNN benchmark；S10/感知 bridge 按原实现 BF16；不擅改成全局 AMP |
| 数据 | `train_4400`；`pool_V22_clean.pt` 7500 pair（1500 source×5 targets）；固定 V22 clean teacher 端点 |
| 同域曝光 | 每 5 步累计 20% Same，80% Cross；2800 步共 53,760 Same + 215,040 Cross = 268,800 |

E 的 Cross 目标强度：30% hiC 锚 λ=.45、30% hiS 锚 λ=1、20% source→hiC 连续插值（λ=.05+.40U）、20% hiC→hiS 连续插值（λ=.45+.55U）。Same 的 target 始终为 source。复用原累计整数配额与抽样 pattern；不要改成单纯每步随机 20% identity。

E 的主损失：

$$L_{lat}=\operatorname{mean}(w_{\lambda}\operatorname{SmoothL1}_{\beta=.06}(z_E,z^*))+ .20L_{Haar}.$$

Cross 权重 $w_{\lambda}=.14+.86\,\operatorname{clip}((.75-\lambda)/.35,0,1)$；Same 权重恒 1。Haar 为一级 LH/HL/HH 的绝对差，系数 1/1/.5。独立 pixel 子样本 loss：

$$L_{style}=.25 L_{moment}+.22L_{VGG-SWD}+.28L_{CNX-SWD},$$
$$L_{pix}=\operatorname{mean}[w_{style} L_{style}+\mathbf{1}_{cross,\lambda>.15}(1.6L_{GSS}+1.8L_{LCN})],$$
$$L_G=L_{lat}+.38L_{pix}+w_{adv}(t)L_{adv}.$$

其中 $w_{style}=1.8$（λ>.60）否则 1；pixel 独立均值不能再乘 4/96 或错误除以 3。保持 VGG/CNX、Oklab/Haar、S10 的原 feature/normalize/projection 实现。E06 只改风格项乘子，不同时改变 GSS、LCN、GAN 或 D LR。

GAN：D 是冻结 VGG/CNX trunk 上 6 个 spectral-normalized 可训练 projection heads。$r=\operatorname{clip}((\lambda-.35)/.40,0,1)$；G adversarial 权重 $w_{adv}(t)=.05\operatorname{clip}((t-350)/300,0,1)$。D 从第 1 步开始，只要该批有效 ramp 非零就按原 hinge loss 更新；G adversarial 分量在 step350 前为零、step650 达到 .05。原先每步先 G 后 D；冻结 D 参数计算 G 梯度，D 用原同批 detach 的图更新。保持 ramp、detach、SN buffer 行为与 G/D 更新时序。D 实际更新次数可能少于 2800，记录真实计数，而不是强行补齐 D 步数。

### 1.3 P-Core 原版配方（P00）

依据：[02_P_CORE.md §1–4](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/02_P_CORE.md)、[Stage C 训练入口](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/stage_c_capacity.py#L117-L162)、[实际训练主体](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/train_common.py#L319-L414)。

| 参数 | P00 |
|---|---|
| 模型 | `PCoreSLFUNet(base_dim=208,u_dim=417,cond_dim=384,use_gamma=True,normalize_u=True)`；44,540,532；末层零初始化 |
| 初始化 | 新建，无 E/P 权重加载；`style_mode=k8, analytic_mode=A0, use_adapter=False` |
| 优化器 | AdamW，peak LR 3e-4，betas=(.9,.99)，WD=1e-4 |
| LR | 前 200 updates 线性 warmup；其后 cosine 到 2e-5 |
| Clip | 1.0，error_if_nonfinite=True |
| Train | 3500 updates，128/update，固定 micro64×2，SWD micro=6 |
| EMA 原版 | beta=.996，等价 lerp 权重 .004，每次 update 后更新 |
| Precision | 主干 BF16 autocast；TF32/cuDNN benchmark；保持 FP32 loss/主权重 |
| 数据 | 109 自配对 + 19 Pool C；总曝光 448,000（381,500 + 66,500） |
| Self 分配 | ER/Imp/Min/Roc/Uki = [28,18,18,18,27]；4/5 steps core，每第五步用全训练集 |
| Pool C | 1200 条 ER/Uki 真画目标；z1=真实目标 latent；Q32=真实目标 Q32；Y16=反向配对源端结构 |
| 417D 条件 | 75% 实例统计 + 25% 目标派随机 K8 原型，保持内部 normalize_u |
| Q32 扰动 | Gaussian sigma=.06，然后逐通道空间中心化 |
| Y16 | drop/blur 合计 .40：各 .20；其他原有 jitter、noise、clamp 全保留 |
| CFG dropout | style=.15，content=.30；非 drop layout scale U[.25,1] |
| gamma | 40% 为 1，其余 U[.15,1] |
| FM | epsilon~N(0,I)，tau~U[0,1]；不训练 E/A3 bridge |

注意 micro64×2、swd_micro6 是 24GB 的源码默认以及后续 V35 重训设置，并非 C2 原始 manifest 实测的独立字段。本轮明确锁死，不让显存 tier 自动改变它们。原始 C2 3500步耗时44.34min；历史 P3/P4 重训约41.5–41.6min。不要将 C2 的 7.248GB 与 P3/P4 的约18.95GB 峰值混记。

P 的 FM：

$$z_t=(1-t)\epsilon+t z_1,\quad v^*=z_1-\epsilon,$$
$$L_{PH}=\operatorname{mean}_b[\sqrt{\operatorname{mean}_{c,h,w}(v_\theta-v^*)^2+.05^2}-.05].$$

Endpoint $\hat z_1=\operatorname{clip}(z_t+(1-t)v_\theta,-5.5,5.5)$；亮度结构辅助 $L_Y$ 见 §2.1，系数 .10。隔步、在 $t\in[.60,.95]$ 且未 content-drop 的样本最多取6，少于2跳过 SWD。图像支路用 S10B 及原始 VGG/CNX/Oklab/Haar：

$$L_{pix}=.25L_{mom}+.25L_{VGG-SWD}+.32L_{CNX-SWD}+.12L_{Haar}.$$
$$g=g_{main}+\min\left(2,\frac{.25\Vert g_{main}\Vert}{\max(\Vert g_{pix}\Vert,10^{-6})}\right)g_{pix}.$$

随后 global clip→optimizer update→全部 EMA 更新。不要把原 SWD 梯度比例 .25 写成固定 scalar loss 系数。A3 仅推理期应用，P00–P07 不改变 FM bridge。

### 1.4 资产门禁与历史边界

必须清点并锁 hash：V18 `ccf_pool_cache.pt`、`test750_struct_cache.pt`、V19 `v19_foundation.pt`、V28 `pool_V22_clean.pt`、Pool C（按真实 `POOL_C_PATH`）、V20 core index bank、V32 `cnx_stiefel_cache` / `k8_cnx417_bank` / `ecore_raw_stats_cnx417`、S10B、A0、ConvNeXt/VGG 权重、E/P 部署权重、A3 priors、任务和参考 manifest、裁判特征缓存。保存源代码依赖闭包（包括未跟踪文件）、Python/Torch/CUDA/driver、数据行 ID/shape/dtype/scale。

现役 student 活动条件/训练损失没有 DINO/CSD/CLIP/LPIPS 裁判；历史 teacher pool/core index 具有 DINO 祖先。保留固定监督血缘，不把“从头训练”误解成“教师全部重造”。禁止使用 DINO/CSD/CLIP/LPIPS 评分作为训练目标、梯度或逐样本训练筛选。评测进程独立，不反传。

**阻塞项：** GitHub 可直接核查 P 主训练循环，但 `exp/v32_nodino/train_ecore_nodino.py`、`exp/v29_biglittle/phase1_train.py` 等未跟踪，部分训练池在历史本机审计中缺失。R4 曾在4090训练，不等于今天所有依赖仍完整。执行者须在原训练节点上恢复真实依赖与版本；缺任何核心资产则对应核心标 BLOCKED，优先跑另一核完整训练，禁止猜写 teacher/loss 或退回 R4 热启动。

---

## 2. 两个确认的实现偏差：修正、数学、单测

### 2.1 Y16：有效样本分母跨 micro 不一致

源码 [L355–369](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/train_common.py#L355-L369)：

```python
w_st = (tau[sl] > .25).float() * (~dc[sl]).float() \
       * y16_clean_m[sl].float() * (gamma_b[sl] > .75).float()
st_m = ((y16_hat - y16[sl]).abs().mean((1, 2, 3)) * w_st).sum() \
       / w_st.sum().clamp_min(1.0)
loss_m = (phuber_m + .10 * st_m) / float(accum)
```

设第 j 个 micro 的有效数量为 $n_j$，逐样本误差为 $\ell_i$，mask 为 $m_i$，K 为累积次数。当前：

$$L_{old}=K^{-1}\sum_j\frac{\sum_{i\in B_j}m_i\ell_i}{\max(1,n_j)}.$$

期望定义的全有效样本均值：

$$L_{global}=\frac{\sum_i m_i\ell_i}{\max(1,\sum_i m_i)}.$$

例如两个 micro 有8/16个有效样本，原法对第一个 micro 的有效样本给予后一个两倍的单样本权重。空 micro 时原法也会使其余有效 micro 的总贡献衰减。换 micro size 将改变数学目标，不只是硬件效率。在当前固定画派拼接顺序下，可能改变类别监督；但这不是已证明的质量损失（Y16 只是辅助项，mask 数量波动和梯度相关性决定真实影响）。

**P01/P03 修复：** 在进入 micro 循环前计算全 batch mask 与全局分母；每个 micro 只累加自己的 numerator。PHuber 仍是原来相等 micro 的平均，Y16 不再除 accum。

```python
w_all = ((tau > .25) & (~dc) & y16_clean_m.bool()
         & (gamma_b > .75)).float()
den = w_all.sum().clamp_min(1.)
for m in range(accum):
    sl = slice(m * micro, (m + 1) * micro)
    # 保持原 forward、endpoint clamp、project_latent_y16_lcn
    phuber_m = pseudo_huber(pred_v, target_v[sl], delta=.05)
    per_sample_y = (y16_hat - y16[sl]).abs().mean((1, 2, 3))
    st_contrib = (per_sample_y * w_all[sl]).sum() / den
    loss = phuber_m / accum + .10 * st_contrib
    loss.backward()
```

本轮等大小 micro；如以后支持不等 micro，PHuber 需乘实际样本比例而非 1/K。日志 `st_acc` 对修正版累加 `st_contrib`，不能再除 accum；对原版保持旧记录。分母不含梯度，不改任何 gate、.10、endpoint clamp 或 Pool C 条件来源。

单测：同一固定输入，FP32 单前向/全 batch loss 与 micro 32×4、64×2 累积在数值容差下相等；覆盖 mask [8,16]、某 micro 全零、全部零、有效数相同、不同行排列。梯度比较相同网络初值、固定 dropout/所有随机输入，记录 max_abs/relative_L2。优先验证 synthetic toy + 真实 P 小批，不把 GPU 非确定浮点加法差异当逻辑错误。固定原版路径对已知手算值通过。正式实验 micro 锁64×2。

### 2.2 SWD：First6 对 ER 的确定性曝光偏置

源码 [L374–385](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/train_common.py#L374-L385) 与 [L586–665](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/train_common.py#L586-L665)。

`hi_idx` 按 batch 原顺序排序，`hi_idx[:6]` 没有打乱。Batch 固定 28 ER → 18 Imp → 18 Min → 18 Roc → 27 Uki → 19 Pool C。每个样本独立进入合法集合的概率 $p=(.95-.60)(1-.30)=.245$。样本位置 i（从0计数）被 First6 选中的概率为 $p\Pr[\operatorname{Binom}(i,p)\le5]$；实际少于2时整步跳过，其概率极小。按各组求和得以下理论近似（并非训练日志，也不是梯度贡献占比）。

| 来源 | Batch 数 | First6 期望曝光占比 | Uniform6 期望曝光占比 |
|---|---:|---:|---:|
| ER self | 28 | 91.37% | 21.88% |
| Imp self | 18 | 8.20% | 14.06% |
| Min self | 18 | 0.418% | 14.06% |
| Roc self | 18 | 0.0118% | 14.06% |
| Uki self | 27 | 0.000241% | 21.09% |
| Pool C（ER/Uki） | 19 | 约 4.65e-7% | 14.84% |

3500步最多1750次 SWD，每次6张；理论 First6 的10,500次曝光中约9594次来自 ER self，Uki self 的期望不足0.03次，Pool C 近乎零。主 FM / Y16 并非没有看到其他派；这里只证明稀疏像素 critic 曝光极端不均匀。ER 的额外监督也可能是历史配方的有益偏置。Uki 上限是否因此受限，须由重训消融验证，不能直接宣称根因已证实。

**P02/P03：** 在合法集合内均匀无放回取至多6；保留原 step 奇偶、合法性 gate、少于2时 skip、SWD micro、投影、梯度比例和上限。独立 RNG 是强制要求。

```python
hi_idx = ((tau >= .60) & (tau <= .95) & (~dc)).nonzero().flatten()
if step % 2 == 0 and hi_idx.numel() >= 2:
    if swd_sampling == "first6":
        pick = hi_idx[:6]
    elif swd_sampling == "uniform6":
        gen = torch.Generator(device=hi_idx.device)
        gen.manual_seed(seed + 100000 + step)  # seed=42，独立子流
        perm = torch.randperm(hi_idx.numel(), generator=gen,
                              device=hi_idx.device)
        pick = hi_idx[perm[:min(6, hi_idx.numel())]]
    else:
        raise ValueError(swd_sampling)
```

不要使用全局 `torch.randperm`、Python random 或 NumPy 全局状态；也不要随机打乱整个训练 batch（那会同时改变 micro 的画派构成、Y16 行为及 First6 定义）。同一合法集合在 P02/P03/P07 使用相同采样规则及 seed。若对选中样本排序以恢复原顺序，必须预先统一，不能仅部分候选排序；这不改变入选概率，但可能影响浮点聚合。保留原 critic 归约行为。

- 日志按 step、目标画派×pool、tau-bin、style-drop 记录 eligible/picked、曝光计数、累计比例，并记录 SWD 真实执行数、每次选样数、主/像素梯度 norm、cosine（定期）、scale、clip 状态。按目标派与 self/Pool C 交叉统计，不能把 Pool C 既计入自配对又单列。
- 统计验证：固定长度和 mask 的 CPU/CUDA toy，6/少于6/空/1 个合法样本；无重复且全部合法；额外抽样不改变全局 CPU/CUDA RNG state。用固定预生成 mask 或模拟 10,000 个 batch 检查经验份额，与理论误差相符。
- 前10步 P00/P02、P01/P03 的主随机张量逐位一致；每100步对主样本和随机变量作 hash 校验，详见 §3。仅 SWD 选择允许变化，SWD 投影本身不因取样改变。

**不将 Stratified6 混进核心 2×2。** Uniform6 每步完全未选中 Pool C 的概率，在所有128位置交换对称、合法样本足够时近似 $\binom{109}{6}/\binom{128}{6}=.3734$。类别计数有方差，但每桶各抽1会将期望强改为每桶16.67%，不是等期望低方差版本。后续可用 $q_h=kN_h/\sum_j N_j$ 的配额，取 floor，再对 fractional quotas 使用依赖随机舍入（总和固定 k、各桶入选数期望=q_h），最后桶内无放回抽样。空桶自然为0；不得把等桶配额宣传为等样本概率。梯度 norm 非线性缩放意味着即便线性像素梯度无偏，最终合并梯度也未必无偏。只有 Uniform6 获得有意义信号且剩余时间充足时，另立完整训练臂研究此方向。

---

## 3. 从头训练的随机流合同与验收

### 3.1 只继承配置，不继承训练权重

`init_mode=random`；生成同核唯一 step0 FP32 G/P 权重，E 同时保存 D 头、SN buffers、固定投影矩阵。所有臂从这一份**未训练**初始状态 deep copy（或严格 load step0）开始。冻结 A0、S10、ConvNeXt、VGG、统计、teacher 数据可以加载。历史 E/P 权重仅允许出现在 evaluator / 固定另一核 / V35 生产对照对象，绝不进入待训练网络 optimizer 参数集合。E 的 D 头不能从 R4 继承。

seed=42 为根；完成冻结资产构建/加载后再显式初始化，避免缓存 miss 的 RNG 消耗改变初始模型。把不同用途 RNG 作为显式命名子流（可采用 `42 + 固定命名偏移` 或 SHA256 稳定派生，禁止 Python 进程随机 hash）；相同模型、相同用途、相同步在所有候选使用相同派生规则。没有必要重新拟合冻结 K8 或 PCA，只因其历史 seed 使用日期。旧 eval 噪声合同亦保留，不能为统一训练 seed 而改变 V35 的测试输入。

| 随机子流 | 需隔离内容 |
|---|---|
| init | G/P 初始权重；E D 头与 SN 初始化分开记录 |
| data | self/pool index；E pair index、Same配额、mode pattern、batch shuffle |
| flow/time | tau、epsilon；E λ、noise |
| conditions | K8 原型、实例选择、Q32 噪声、Y16 drop/blur/jitter、ds/dc、layout scale、gamma |
| swd-select | Uniform6 专用，seed+100000+step |
| swd-project | P/E 逐步 QR 和固定投影，保持原形状/规则、根 seed42 |
| gan | 若原 D/G 代码内部随机，显式隔离；记录固定 D 投影 |
| eval | 与训练完全独立，锁定 V35 任务和噪声 |

可以预先生成全部索引/布尔 mask/标量时间序列；大张量噪声用逐步局部 generator 产生，无需落盘几百 GB。若底层函数没有 generator 参数，改为接收预采样张量或用显式 fork RNG/恢复状态的受控方法，验证不影响主流。先冻结实现再跑正式臂，不让不同候选多消费主随机流。

### 3.2 单测与运行时证据

- P00/P02、P01/P03 初始权重哈希相等。前10步所有主随机输入逐步 `torch.equal`，不仅第10步。至少覆盖 `idx_self,p_pick,tid,sub_k,u-choice,tau,eps,q_noise,y16 masks/jitter,ds,dc,lscale,gamma` 及 SWD 投影。不同轨迹下 forward/loss/梯度不要求相等。
- E 各臂同理验证初始 G/D、固定投影、抽样 pair、λ、noise 与感知投影。
- 正式运行每100步记录主随机张量的 canonical hash；推荐轻量 rolling digest 覆盖所有步的索引/seed/mask，重型噪声 hash 在采样检查点执行。hash 比较不同 arm 不应出现未解释的 mismatch。
- 初始化 `optimizer.state` 为空；首个正式 update 为1，不存在 burn-in 或先训练再清计数。训练调度按照整个2800/3500步计算，禁止改 scheduler 分母。
- 只在 NaN/Inf、OOM、合同错误、硬件或安全故障时中止。正常质量低的候选仍训练满；未完成臂标 INCOMPLETE/FAILED，不作为负质量结论。
- 相同 seed 与随机输入是减少方差的控制，不等于跨GPU浮点逐位确定；cuDNN benchmark、TF32、并行 kernel 的确定性边界必须披露。原配方 seed42 控制本身也改变了历史 seed，不能称旧 checkpoint bit-exact 重现。

---

## 4. 完整 EMA 扫描（从 step0 建立影子权重）

### 4.1 固定与预热必须是两个因素

固定 EMA：$\bar\theta_t=\beta\bar\theta_{t-1}+(1-\beta)\theta_t$，$\bar\theta_0=\theta_0$。在第 T 步，第0步的权重系数为 $\beta^T$；所有0至k步状态的总系数为 $\beta^{T-k}$。例如 P3500 固定 .999 保留约3.01% step0 系数、前500步合计约4.97%；E2800 固定 .998 前400步约0.819%。这说明早期状态可能混入长 EMA，不能直接推出这些状态是“垃圾”或质量下降必然由此造成。旧 V22 .996/.997/.999 分数 73.67/72.17/70.83 仅是相关证据，不是本代模型的因果结果。

合作者提出的 `min(beta_target,(1+t)/(10+t))` 不适合本预算：在 t=1000 时仅 .99109，t=3500 时 .99744；目标 .998 / .999 分别要4490 / 8990步才达到，两个候选在本训练周期内轨迹完全相同。不能采用其“1000步锁死”的解释。

本轮明确采用**自定义有上限的逆时间预热**（不声称是 EDM 标准公式）：

$$\beta_t=\min(\beta_*,\max(0,1-2/t)),\quad t=1,2,\ldots$$

第1/2步 beta=0，step0 权重立即无残留，.998 于约1000步达到目标，.999 于约2000步达到。此方案与固定衰减分别保存，不用预热替换固定结果。原版固定 beta 原封不动。

| EMA id | E | P | 备注 |
|---|---:|---:|---|
| fixed_990 | ✓ | ✓ | 半衰期69 updates |
| fixed_992 | ✓ | — | 86 |
| fixed_994 | ✓（原版） | ✓ | 115 |
| fixed_996 | ✓ | ✓（原版） | 173 |
| fixed_998 | ✓ | ✓ | 346 |
| fixed_999 | — | ✓ | 693 |
| ramp_998 | ✓ | ✓ | 上述预热，最终 beta=.998 |
| ramp_999 | — | ✓ | 上述预热，最终 beta=.999 |
| online | ✓ | ✓ | 非 EMA 诊断 |
| 合计 | 6 EMA + 1 online | 7 EMA + 1 online | E 7套，P 8套 |

13 核心训练（7P+6E）=85 EMA、13 online、98套终点权重。15目标训练（8P+7E）=98 EMA、15 online、113套终点权重。不要把 EMA 数量当成独立训练次数。

### 4.2 实现、显存与恢复

在第0步复制参数/必要 buffer；每次成功 G/P optimizer update 后、裁剪与更新已完成时，用 FP32 shadow 更新。对模型实际存在的 buffer（尤其可能的 non-trainable 状态），审查原 EMA 行为并统一规则；不得对 D 做生成器 EMA。若模型含 BatchNorm/SN 等变化 buffer，明确复制/平均策略，原控制与候选保持一致。

```python
@torch.no_grad()
def update_all_emas(online_params, ema_shadows, step):
    assert step >= 1
    for spec, shadow in ema_shadows:
        beta = spec.beta if spec.kind == "fixed" else min(
            spec.beta, max(0., 1. - 2. / step))
        torch._foreach_lerp_(shadow, online_params, 1. - beta)
```

按实际 dtype/device 分组调用 foreach，检查参数名和顺序。在线参数为 FP32（若不是则显式转换并标明开销）。P 每份约178.16MB FP32，E 每份约44.53MB；相比原1份 EMA，P 额外约1.07GB，E 额外约223MB。8P+7E 终点全部113套约13.6GB（十进制，仅参数，未含 optimizer/metadata/中间保存）。显存、读写带宽、同步、评测加载时间实际计入墙钟。优先驻 GPU shadows；如果不满足显存安全阈值，先检查非必要模型常驻、使用明确的 pinned/offload 方案并实测时间，保持同组训练 micro 不变。不可减少 EMA 种类却仍标全扫完成。

验收：toy 标量/矩阵序列与直接加权一致，固定 .994/.996 对原实现数值等价；ramp 首两步、1000/2000步转折、T 终点验证；中断恢复必须恢复全部 shadows 与 step 数，不重置 EMA 计数或从最终权重猜历史平均。中间 500/1000/2000/2800/3500（P）、400/800/1600/2200/2800（E）至少保存在线与原版 beta，及完整可恢复状态；终点保存全部 EMA 与 online。中间结果用于事后曲线，不据其提前剪掉候选。

---

## 5. Muon + AdamW：完整轨迹的可复现候选

### 5.1 原则

P06、E05 是**特定 RMS 标定混合优化器配方**，不是对所有 Muon 实现的普遍比较。不得调用 R4 收敛态标定、零 LR burn-in、Tail-SWA。Muon 从 step1 就参与完整 warmup/cosine 学习。保持原损失、梯度裁剪、batch、训练曝光、冻结数据与评价。P 的对照是从 P00–P03 选定的对应原 AdamW 轨迹，而不是 P04/P05 学习率胜出后又同时改变 LR；E 对照为 E00。这样避免将“换优化器”和“换峰值学习率”混成一个因素。

对矩阵形状 $m\times n$，理想 partial-isometry 的 $\operatorname{RMS}(U)\simeq1/\sqrt{\max(m,n)}$，而 NS5 是有限迭代近似。直接按同一个标量 LR 更新不同宽度卷积层，会产生维度相关尺度差。故采用下面的逐层尺度匹配，目的是减少步长混杂，而不是证明它完全消失。

### 5.2 参数组与算法定义

候选预设：内部 encoder/bottleneck/decoder 空间主干中 `nn.Conv2d.weight`、`nn.Linear.weight`（4D/2D）为 Muon；卷积按 `[out_channels, in_channels*kh*kw]` 展平。排除 input/output heads、条件映射/FiLM/AdaGN/SPADE 调制映射、归一化、bias、embedding 与非模块化特殊权重，归入 AdamW；若 attention fused 参数不在所定义白名单，保留 AdamW。E 的 D 全部原 AdamW。执行者按恢复后的真实模块名输出 `param_groups.json`（name、shape、numel、理由），人工复核；只允许白名单明确的 2D/4D，覆盖所有 trainable params 且无重复。排除 grouped/depthwise 等语义不明确卷积，若存在记录实际名单。不能按“所有 ndim≥2”静默扩大范围。

建议 Muon 矩阵动量 $M_t=.95M_{t-1}+g_t$，Nesterov 方向输入 $g_t+.95M_t$（这里系数整体缩放在最终 RMS 归一化后影响有限，仍需明确实现）。NS 使用固定5次迭代、FP32 输入归一化及已验证的 BF16/FP32 计算路径。推荐固定常见 quintic 系数 `(3.4445,-4.7750,2.0315)`；宽/高矩阵的转置、Frobenius norm 防零、迭代及最终转回 shape 必须明确、单测、锁 hash。参考实现伪码（执行者须按真实 torch 版本测试）：

```python
# x: FP32 momentum direction, already flattened [out, in]
# Work in an orientation where rows <= cols for cheaper XX^T.
transposed = x.shape[0] > x.shape[1]
X = x.T if transposed else x
X = X.float() / X.float().norm().clamp_min(1e-7)
# Use FP32 here as reference; if BF16 implementation is chosen,
# validate parity/finite behavior and freeze it before all Muon arms.
for _ in range(5):
    A = X @ X.T
    X = 3.4445 * X + (-4.7750 * A + 2.0315 * (A @ A)) @ X
U = X.T if transposed else X
```

这是实现规格而非已验证最优 Muon kernel；生产可复用仓库已验证 NS5 例程，但不能额外再乘形状尺度（RMS 归一化已补偿它）。明确梯度为全模型 clip 之后的梯度，moments 初始化为空/0。若无 grad，按照原 AdamW skip 语义不更新参数；有零梯度时仍需按动量状态计算方向（动量可能非零），仅在最终方向 RMS 极小/零时方向更新为0，decoupled WD 按统一规则处理。非有限值失败，不用任意 clip 偷救。AdamW 子组使用原控制组 LR/betas/WD；固定调度一致。

### 5.3 从完整 AdamW 控制轨迹标定每层每阶段 RMS

在 P00–P03 和 E00 从 step0 训练时，对所有可能的 Muon 矩阵记录 step 1/10/25/50/100 及每100步、末步的方向更新 RMS。使用真实 optimizer 参数更新前后差值，减去 decoupled WD 的贡献，或从实际 AdamW moments/bias-correction/eps 重构方向部分并做抽样数值对照：

$$\rho_l(t)=\frac{\operatorname{RMS}[(W_{l,t}-W_{l,t-1})+\eta_t\lambda_{wd} W_{l,t-1}]}{\eta_t}.$$

采样 step 必须是成功更新且 LR>0，记录 actual LR、grad norm、moment state、weight RMS、方向 RMS、WD RMS、clip factor；纯 logging 不消耗训练随机流。若差值测量受有限精度影响，以 bias-corrected AdamW 方向表达的实测复核值为准。控制原实现用何种 fused/foreach/eps，以源码和环境为准。禁止以理论 0.229 或手填0.2冒充实测。

冻结对应对照臂的逐层参考 trace，按时间线性插值，必要时采用预注册的鲁棒平滑（默认不平滑）。P06 用选定目标配方的原 LR AdamW 对照，E05 用 E00。初始参考不存在或参数名不匹配则 Muon 阻塞。不同候选自己的更新幅度不能反过来动态拟合对照。

每层方向更新：

$$\Delta W_{l,t}=-\eta_t\rho_l(t)\frac{U_{l,t}}{\operatorname{RMS}(U_{l,t})+10^{-8}}-\eta_t\lambda_{wd} W_{l,t-1}.$$

若 `rms(U)<1e-8` 仅保留 decay（有 grad 但零方向的情形）。用原峰值 LR 与原 warmup/cosine；P/E 保持各自不同基准。报告标定误差分布（目标比/实际比）、参数组规模、每层实际 update/weight RMS、step耗时。用第1/50/200/中段/末段抽样核对。该配方近似匹配控制组的方向更新元素 RMS，而不是所有层严格相等；插值、eps、轨迹和动量统计不同。尤其 E AdamW β1=.5 与 Muon .95 动量不同，若胜出，只能归因于此混合优化器配方的净效应，不是单独谱方向的100%因果证明。

### 5.4 上机前单测

矩形/方阵/1×1/3×3卷积 flatten 与恢复；宽矩阵转置；零/非有限梯度；不同形状单位 RMS；一次 decay；moment state 连续更新与 resume；两个优化器不重复不漏参数；参考 trace 的插值；合成轨迹数值验证 `RMS(direction_update)/(eta*rho)` 接近1；G/D update order。先 CPU toy，再真实模型短 smoke；smoke 从独立 scratch 目录执行，之后正式训练仍重新从 step0 开始。没有可验证实现则 P06/E05 标 BLOCKED，不用 AdamW 冒充。

---

## 6. 实验矩阵（核心 13 次、目标 15 次）

### 6.1 P：四臂完整析因 + 优化搜索 + 纹理监督追加

以下所有 P 的独立训练均 3500 updates、batch128、micro64×2、seed42，step0 参数一致。未指定项沿用 §1.3。A3、E 草稿、P8 sampler 均冻结在评测侧。

| ID | Y16 | SWD选择 | Optimizer / Peak LR | SWD norm比 | 对照/问题 | 优先级 |
|---|---|---|---|---:|---|---|
| P00 | micro | First6 | AdamW 3e-4 | .25 | 原配方 seed42 控制 | S |
| P01 | global | First6 | 同 P00 | .25 | Y16 单修正 | S |
| P02 | micro | Uniform6 | 同 P00 | .25 | 抽样单修正 | S |
| P03 | global | Uniform6 | 同 P00 | .25 | 两项同时修正 | S |
| P04 | B* | B* | AdamW 1.5e-4 | .25 | 半峰值 LR | S |
| P05 | B* | B* | AdamW 4.5e-4 | .25 | 1.5倍峰值 LR | S |
| P06 | B* | B* | §5 Muon+AdamW，3e-4 reference schedule | .25 | 混合优化器 | S |
| P07 | U* | Uniform6 | AdamW 3e-4 | .40 | 纹理梯度比例（同 P02/P03 的一个对照） | A |

B*：从 P00–P03 根据 §8 的固定原版 EMA 和预注册规则选择目标配方，若没有足够收益则选择 P00。U*：在 P02/P03 中按同一规则选择，若无可靠差别默认 P02；P07 始终相对 U* 做单变量实验，即使 B*=P00。注意 B*/U* 只传 Y16/SWD 配置与其他未改项，**绝不传 checkpoint**。若正式一级原版 EMA 未有足够锚点括区，先补相邻工作点再选择；若仍无共同括区，不声称胜出并默认原控制。

P04 / P05 全 LR 曲线按 .5× / 1.5× 缩放，warmup仍200步，终点 LR 分别 1e-5 / 3e-5。这样测峰值/整体尺度，不混入衰减比。P06 用 B* 原3e-4控制轨迹标定，不能把 P04/P05 的赢家 LR 同时引入。P07 只改梯度范数目标 .25→.40；仍 min(2,ratio)，不改 high-t window/频率，不同时乘时间 Jacobian。

2×2 分析：固定 fixed_996；同旋钮先报 C/S/Top/LPIPS/Same150；同内容锚分别插值计算。对任一指标 $M$，

$$E_Y=\tfrac12[(M_{01}-M_{00})+(M_{03}-M_{02})],$$
$$E_S=\tfrac12[(M_{02}-M_{00})+(M_{03}-M_{01})],\quad I=M_{03}-M_{02}-M_{01}+M_{00}.$$

报告主效应和交互的 source-cluster paired bootstrap CI，特别看 ER/Uki 各120 Cross任务及 Pool C 曝光、Same150。若 P02 降低 ER 而提高 Uki，要明确是重新分配监督带来的取舍，不可只报平均增益。若 CI 含0，不用“无作用”等价措辞。P03 非必然优于 P00，保持原版控制是合法结果。

### 6.2 E：优化器及 G/D 平衡 + 单步风格追加

所有 E 独立从同一 step0 G/D 权重开始，2800 G updates、batch96、micro32×3、seed42。原 LR 共同倍率、判别器训练/更新条件、GAN 启动、教师端点及 Same 目标不变。每臂只改指定因素。

| ID | G optimizer / LR / beta1 | D peak LR | 风格 pixel 子项乘数 | 对照/目的 | 优先级 |
|---|---|---:|---:|---|---|
| E00 | AdamW 4.5e-4 / .5 | 2e-4 | 1 | 原完整配方 | S |
| E01 | AdamW 3e-4 / .5 | 2e-4 | 1 | 降低 G LR | S |
| E02 | AdamW 6e-4 / .5 | 2e-4 | 1 | 提高 G LR | S |
| E03 | AdamW 4.5e-4 / .9 | 2e-4 | 1 | G 动量 | S |
| E04 | AdamW 4.5e-4 / .5 | 1e-4 | 1 | 改 G/D LR 比 2.25→4.5 | S |
| E05 | §5 Muon+AdamW，4.5e-4 reference schedule | 2e-4 | 1 | 生成器混合优化器 | S |
| E06 | AdamW 4.5e-4 / .5 | 2e-4 | 1.30 | 仅提升 moment/VGG-SWD/CNX-SWD 风格梯度 | A |

E01/E02 保持 G 末端 LR 为其峰值8%，D 不变；E04 只改变 D 全 LR 曲线倍率，G 不变。E03 仅 G β1，β2=.99，D 动量=.5；E05 AdamW 子组使用原 G 配方，D 仍原配方。E06 乘 $w_{style} L_{style}$ 而不是整个 $L_{pix}$，不改变 latent loss、GSS、LCN、.38、GAN .05 或 D LR。组合「E06 + GAN .075 + D LR1e-4」未被纳入本轮，只有单项证据后才做从头联合训练。

所有 E 记录 G 各损失项及加权贡献、D hinge 与真实/生成 score、ramp 非零比例、D 实际更新次数、G/D 梯度和 update RMS。E 特别关注等内容 C=.78/.72、强编辑 λ1、ER/Uki、Same150。训练结束若 E-only 改善，不自动推断 E draft 对 P 有益，必须 §8.5 组合评价。

---

## 7. 16h 墙钟计划及工程执行

### 7.1 实际成本依据与预算核算

R4.1 报告 `R4_RECIPE_TUNING_20261130.md`（§6 训练时间表，2026-11-30）：P AdamW 600步约7.49min，Muon-Std 400步5.30min；E AdamW 500步4.70min，Muon-Std 400步4.09min。线性外推 P3500≈43.7/46.4min，E2800≈26.3/28.6min。P 的历史完整 C2 44.34min 验证量级。**E 时间来自短训练外推，新增 RMS logging/多 EMA、scratch 初期与资产加载成本待测，绝不是已经实测完整 E 耗时。**

| 项 | 纯训练预算/臂 | 一级评价（2 EMA×3点） | 单臂估计 |
|---|---:|---:|---:|
| P | 44–49min | 8–10min（每点80–95s 假设） | 52–59min + 额外初始化/IO风险 |
| E | 26–32min | 3–5min（每点约35s 假设） | 29–37min + 额外初始化/IO风险 |

核心13次纯训练按 P45/E28 为 483min=8h03；目标15次为556min=9h16。按更谨慎 P48/E30，目标15次=594min=9h54。一级评测：核心 78点（58,500张任务输出）；15次 90点（67,500张）。以 P1.5min/E.6min 预算，目标一级约97.2min。二级见 §8.2，最多额外99点（74,250张），约107.25min，同样仅是估算。按谨慎值 + 45min预检 + 45min终评约889min（14h49），仍有约71min机动，须覆盖初始化、存盘、重试及实际多 EMA开销。若把所有113套权重立即每套3点，则339点（254,250张），不值得挤压完整训练。不要把 339 个评价点当成339次训练。

### 7.2 目标执行表（所有时间均为自授权启动起累计墙钟）

| 时段 | 阶段 | 内容 | 累计完整训练数 |
|---|---|---|---:|
| 00:00–00:45 | S0 | 资产/source manifest、预检、单测、smoke、评价缓存、吞吐标定 | 0 |
| 00:45–02:15 | S1 | P00、E00 全程训练+一级评测；记录 Muon trace | 2 |
| 02:15–05:15 | S2 | P01–P03 完整析因；各臂记录 AdamW trace；冻结 B*/U* | 5 |
| 05:15–07:15 | S3 | P04、P05 完整 LR 搜索 | 7 |
| 07:15–09:00 | S4 | P06、E05 Muon（提前保证优先级） | 9 |
| 09:00–11:30 | S5 | E01–E04 完整训练 | 13 |
| 11:30–13:00 | S6 | P07、E06 追加，按实际余量逐臂 admission | 15（目标） |
| 13:00–15:15 | S7 | 二级 EMA/online 展开，等C复核及补必要点 | 15 |
| 15:15–16:00 | S8 | 最终组合/错目标/密扫缺口，统计、保存，锁 ledger | 15 |

这不是要求按时钟强制杀训练的脚本。首臂实际 `train_s / ema_s / eval_s / io_s / init_s` 分开记录，重新预测每臂成本，并使用 10–20% 安全余量。优先完整 13 次核心 + 必要 EMA 评价；S6追加优先 P07、其次 E06，若 P02/P03 强烈退化仍可做 P07 作为独立机制试验，但不是默认生产配方。若预算不够就延后候选，不削减更新数，不提前判负。若 Muon 实现未通过或缺 E 资产，标 BLOCKED，空余转给已预注册可执行的完整训练，不临时伪造替代损失。

**Admission 规则：** 预留二级/终评及 15–20min 安全收尾（根据已实际完成覆盖动态更新）；只有 `remaining >= estimated_full_train + essential_level1_eval + reserve` 才启动新臂。超过预留时间停止接单；若意外超时，安全保存该臂完整 resume 与 status，不将 partial checkpoint 当正式候选。在后续授权窗口只允许恢复同一臂原完整状态。若提前完成且所有核心候选已评价，可进入 §10 预注册顺序的新完整臂。16h 是墙钟硬上限，未执行原因逐项登记。

### 7.3 实现结构（拟新增接口，不是当前已存在的命令）

```text
exp/r5_scratch_search/
  configs/recipe_16h.json       # 展开每个臂的具体参数，禁止隐式 legacy defaults
  assets.py                    # 源码依赖闭包、数据/权重 hash、离线检查
  random_streams.py            # seed42 和命名子流、step0 文件、输入 digest
  p_train.py                   # 基于真实 V34 训练实现的最小显式修改
  e_train.py                   # 基于恢复后的 V32 E 原入口的完整训练
  ema.py                       # fixed/ramp 影子、序列化
  optim.py / muon_trace.py      # 参数组、校验、参考轨迹与 RMS-Muon
  evaluate.py                  # V35 locked schedule、逐任务 test750
  statistics.py                # matched-C、paired bootstrap、2×2
  queue.py                     # admission、状态、恢复、两级评价、报告
  tests/                       # 对照、数学、恢复和验收
```

不得从 R4 warm-start 入口照搬初始化；可复用其经过验证的低层损失实现、日志、checkpoint 基础设施、批量 evaluator 和统计工具，前提是对原始训练路径做 equivalence test。生产入口默认行为不修改。新输出根 `runs/r5_scratch_search/`，与 V35/R4 隔离。每臂 unique ID / recipe hash / init hash / asset hash / protocol hash。正式启动前生成 resolved plan：每臂是否可实现、依赖、训练步数、初始化模式、预计成本、EMA、评价点；任何 `warmstart_from_ema=true`、生产路径指向 trainable model 的配置一律失败。

推荐预检/启动 CLI（实现并测试后才可用；不要直接复制未实现命令启动）：

```bash
cd /root/Workspace/WEAVE
# 使用训练节点上经验证的 cu121 环境；先确认真实路径
/opt/conda/envs/cu121/bin/python -m exp.r5_scratch_search.queue --config exp/r5_scratch_search/configs/recipe_16h.json --plan-only
/opt/conda/envs/cu121/bin/python -m exp.r5_scratch_search.queue --config exp/r5_scratch_search/configs/recipe_16h.json --preflight
# 通过后，在用户授权时启动独立 tmux，串行单 GPU
# tmux new-session -d -s cleave-r5-scratch '... --wall-hours 16 ...'
```

`--plan-only` 不产生训练/评测或分配 GPU；`--preflight` 检查实际资产、源码、依赖、磁盘与显存、单测及短 smoke，不能加载生产 EMA 到正式训练模型。训练进程与评测进程 GPU 严格串行，CPU 统计可并行；特征权重离线缓存；尽量保留已验证批量评分方式，避免反复写几十万 PNG，逐任务 JSON/CSV 必须完整。显存以真实 free/peak 判断，尤其 P 多 EMA/Muon 可能增峰值。不要杀无关进程。记录每分钟温度、功率、显存、GPU利用率，记录 CUDA OOM 与 retry。

每200步或≤5–10min（选择更频繁的一项）atomic resume；保留最近2份及指定轨迹节点。包括 online、全部 EMA、G/D、D optimizer、AdamW/Muon states、scheduler step、Python/NumPy/CPU/CUDA RNG 与子流、sampler、数据曝光计数、训练阶段、init/recipe/asset hash、Muon trace hash。写临时文件后原子 rename；读前检查完整性。区分 checkpoint 和 `weights_only` 评测产物。中断恢复只允许同臂同 config/source/assets/init，从最近完整 update 状态继续，无重热身/重置 optimizer；这不是从另一 checkpoint 做续训。新配置新目录。S0 做 4-step 连续 vs 2+resume+2 的 toy 和真实 smoke 对照，检查 EMA、G/D 与 RNG。旧 `*_final.pt` 不含 optimizer，禁止作为 resume。

---

## 8. 评价矩阵、选型与统计

### 8.1 评价合同

完整 canonical test750 是本轮唯一正式质量评价口径：每个工作点验证750 unique task_id，Cross600/Same150、source/target id 一致，固定 reference bank、源特征、噪声、S10B、预处理和指标版本；统一 RGB `[0,1]`，LPIPS 的 reference 与 generated range 正确，Identity 自检接近0；原评分 JSON 不覆盖。Cross600 为主迁移指标，Same150 分开报真实保真，All750 同时导出以匹配论文既有图。任何工件缺行、错 ID、非有限值、失败图片不可标完成。

E-only 使用 frozen standalone E 测试路径；P 候选固定 V35 原 E+A3 和 P8 solver/schedule。新 E 对 P draft 的影响仅在最终组合评价另测。不要修改 A3、CFG、调度来帮某个训练臂获胜；不同核不能共享旋钮概念。模型大小、步数、精度、部署合同不变；推理调参是以后独立实验。

评价输出至少含 `dino_c`, `dino_s`, `csd_top1`, `lpips`, target margin, source_lock/pred_eq_src, per_target, gray SSIM（有一致实现时）及 Same150 的 C/LPIPS/Top1，报告逐任务分布和视觉样本。只在测试端使用裁判。因为 test750 已用于历史/本轮选型，单 seed test750 是开发/研发结果，不是独立泛化显著性证据；真正生产替换建议再用 seed43 和 Artist-Holdout-750 独立复核（不占本轮16h，3060后续可执行）。不要引入 dev200。

### 8.2 三级评价漏斗

**一级：全部完成训练臂。** 每臂原版 beta + 一个候选 beta：P fixed_996、ramp_998；E fixed_994、fixed_996。每套先测3个 full750 点：

| 路径 | 一级固定工作点 |
|---|---|
| E λ | .50 / .75 / 1.00 |
| P s | .60 / 1.00 / 1.50 |

其中 P00–P03 的因果析因只用 fixed_996；E 各超参数单变量比较优先 fixed_994。另一 EMA 仅提供早期研发选型提示。选择 B* 时不得利用预热 EMA 的结果混入析因。若 C 锚不括住，优先补相邻真实旋钮（P .72/.85/1.25；E .60/.90/.40），记录附加成本。全部完成训练但未评价的 arm 状态 `TRAINED`，不能当 DONE。

**二级：每核基线 + 最多2个有竞争力候选。** P00/E00 必须进入。剩余2席按下述规则选：有预设优先指标和无明显退化者优先；保留不同内容区间的强候选，不单按一个标量压掉互补前沿；候选不足则不凑数。固定同样3点展开所有未评 EMA 和 online。最多 P 3臂×6新增权重×3点=54点；E 3臂×5新增权重×3点=45点，共99新增点。一级/二级对已有结果按精确 `arm/init/weight_hash/ema/knob/eval_protocol` 去重复，不重新跑同一权重配置。时间紧则先完成两个基线与每核第一名的全 EMA；其他权重仍落盘排队，未展开者标 `NOT_EVALUATED`，不能宣称其所有 EMA 无效。不同 EMA 只改变影子权重，不是独立训练 seed。

**三级：最终前沿实测与双核组合。** 优先入围的 E/P 每核一套权重补足官方曲线的必要点。E 补 .40/.55/.60/.65/.90；P 补 .65/.72/.75/.85/1.25；若生产新最优在其他旋钮区间，可补有意义相邻点，不能用插值冒充已测图。固定原版相应点缓存可复用。再做 §8.5 组合、错目标、逐类/保真及固定任务视觉图。如果时钟不足，先完成主要锚点的实测括区、至少一档 wrong-target 与组合核心三点，其余保留待评，不作正式替换承诺。完整 dense .01 扫描不纳入本轮。

### 8.3 等内容前沿与决策规则

固定锚：E C=.78/.72（另 .85 作补点诊断）；P C=.72/.61/.50（强端另报 s1.50）。每核按实际旋钮顺序找相邻实测 C 括区。若非单调（历史 E/P 均可能），保留每个连续相邻的真实括区，预先规定选择规则：主要析因比较使用与历史对应工作点最近的连续段（有歧义时先补点）；探索前沿可选择更优实测 segment，但需标为探索，不能把不同指标来自不同段合成一个虚拟工作点。只同核插值；严禁跨核、端点钳制、无括区外推。所有指标在同一插值比例下计算；插值 Top1 是对期望比例的估计，不是某张真实插值生成图的分类率。

每个锚计算与 seed42 原控制、V35 冻结曲线的 ΔS、ΔTop1；同旋钮也报 ΔC、ΔLPIPS、Same150，逐类 ER/Uki 报告不掩盖取舍。建议采用以下预注册实用阈值（候选选择规则，不代表质量提升已经发生）：

- 同内容可比锚的主目标：ΔS≥.005 或 ΔTop1≥3pp，另一指标不劣（ΔS≥−.005、ΔTop1≥−2pp）。支持采纳的正向主指标 paired 95% CI 应排0；非劣用对应单侧/双侧区间边界确认，CI不够窄则标不确定，不能把 p>0.05 当作非劣。单 seed/多次筛选下的 CI 为探索性，第二 seed 再确认。
- 多锚整体：至少一个主要锚达主目标，其他共同锚不能出现实质退化；未括住的主要锚需补点，不得忽略。Same150 按相近内容/强度工作点检查 ΔC≥−.005、ΔLPIPS≤+.005、ΔTop1≥−2pp，固定强端 s1.50 目标 Top1 下降≤2pp 作为保护门；E λ1 同理另报，若牺牲强端换取高内容，只能作为局部候选，不是全域替代。LPIPS 在跨风格上不是越低越好，主要作为辅助内容/保真度指标。
- 主比较的规则不为了某个结果临时改变。并列时优先选无多处退化、共同锚覆盖更完整者，再比较平均 ΔS、平均 ΔTop1；若不能形成明确胜者，保留 Pareto 不可互相支配的候选。B* 必须选一个目标配方继续工程：有可靠优势者优先；若无明显收益/边界不清，P00 作为保守 B*。U* 默认 P02，除非 P03 有可靠优势。不得把该决策说成其他配方无效。
- 二级选入围可以采用更宽松的探索趋势（正点估计、有潜力局部前沿），不要用正式采纳门将所有新臂过早排除；将入围原因记录清楚。若某候选的另一 EMA 显著更好，它可以进入二级，但 P00–03 固定 beta 析因仍不变。

### 8.4 配对 bootstrap 与结果级别

同 task_id 对齐，source cluster 为抽样单位（150源，保留该源对应5个目标；Cross/Same 分列）；2000 bootstrap draws，统计 seed=42 的独立子流，与训练无关。每个 draw 重算 C/S/Top1/LPIPS 均值，在合法相邻段内重算 matched-C 比例，对2×2四臂使用共同 draw 计算主效应/交互；无括区 draw 单独报告覆盖率，不能替成最近端点。有效 draw 比例过低（建议<95%）时补点或不报该锚 CI。报告 mean、区间、实际 n、源簇数、bracket 与有效 draw 比例；按 target 切片的 bootstrap 仍尊重源簇。多候选选择和相关锚点意味着普通区间不是无条件验证整个搜索过程；不宣传为所有比较家族错误率控制。无需为此在本轮增加训练 seed 数，第二轮 seed43 做预先确定的原版 vs winner 确认。

### 8.5 双核组合（不重新训练）

在最终入围权重确定后，固定 P8 调度、A3、S10B、same/noise 合同，测试四格：

| E | P | 用途 |
|---|---|---|
| V35 E | V35 P | 生产对照 |
| 新 E | V35 P | 草稿变化单独贡献 |
| V35 E | 新 P | P 权重变化单独贡献 |
| 新 E | 新 P | 联合采用是否成立 |

核心 s=.72/1.00/1.50 全750。已存在同配置实测复用，不另生成；记录 E-only 的胜出区间和 P 路径的改变。若两个单核分别改善但组合回退，保留较优单核搭配或原 V35，不假设收益可加。错目标控制优先 P s1.00、E λ.75/1.00 至少各一档（另设正常正确目标对照），错目标只替换原规定的目标条件，其他随机变量固定；输出真实目标指标、源锁、Same，并锁 wrong-tid 规则。固定无挑选 source_id 跨画派可视化与失败案例，避免只展示漂亮样本。

---

## 9. 交付规范与硬性开工验收

### 9.1 运行配置最低字段（示例，不是已实现代码）

```yaml
experiment: CLEAVE_R5_1_Scratch
wall_hours: 16
seed: 42
initialization:
  mode: random_step0
  load_production_generator: false
  load_cross_arm_trained_weights: false
  optimizer_state_at_start: empty
  start_step: 0
  quality_early_stop: false
  zero_lr_burnin: false
P:
  params: 44540532
  updates: 3500
  effective_batch: 128
  microbatch: 64
  swd_micro: 6
  ema_fixed: [0.990, 0.994, 0.996, 0.998, 0.999]
  ema_ramp: [0.998, 0.999]
E:
  params: 11131268
  updates: 2800
  effective_batch: 96
  microbatch: 32
  pixel_micro: 4
  discriminator_init: random_step0
  ema_fixed: [0.990, 0.992, 0.994, 0.996, 0.998]
  ema_ramp: [0.998]
evaluation:
  protocol: test750
  baseline: V35_Final
  same_bypass: false
  cross_core_interpolation: false
```

实际机器配置必须包含每臂完全展开的 optimizer/loss/LR、固定参数组与源码/数据哈希、resume key、EMA 与 eval plan。不要把上面简化 YAML 当可直接运行文件；runner 应验证解析后的生效值，尤其不要保留 R4 默认 init。P04–P06 依赖 B* 选择结果，P07 依赖 U*；须将父对照配方 ID、对应权重 *仅评价使用* 的 hash、选型证据和 resolved recipe hash 写入 ledger。训练周期子臂直接使用其父配方和同核 step0，只改变完整 updates 与余弦 scheduler horizon。

### 9.2 必须通过的开工检查

| 门 | 验收条件 |
|---|---|
| A0 资产与源码 | 冻结权重、真实数据、原始 E/P trainer 依赖齐全，source/cache hash 可核验；缺失阻塞对应核心 |
| A1 初始化 | 所有正式臂从同核未训练 step0 初始化，G/D/P trainable 集合正确，无生产权重/optimizer 加载，空 state，首 update=1 |
| A2 原配方 | 原始 loss、mask、采样顺序、LR、G/D schedule、EMA、precision 与原实现一致；新 seed42/RNG隔离是显式共同改变 |
| A3 Y16 | micro/global 手算差异正确；global 全batch与梯度累积数值等价；全零/空micro处理 |
| A4 SWD | 合法均匀无放回；经验曝光符合理论；独立 generator；P00/P02 及 P01/P03 前10步主随机输入逐位相同 |
| A5 EMA | fixed 和 ramp 数学单测；全影子状态保存恢复；显存/耗时实测；不改原 beta |
| A6 Muon | 白名单/参数组覆盖、NS5/RMS/zero/WD/state、实测对照 trace、真实 smoke 通过；否则仅 Muon 阻塞 |
| A7 Eval | V35 原权重复测，任务750/600/150、range、decoder、P8 schedule 正确；原对照差异有说明 |
| A8 Runner | 步数/曝光计数、幂等状态、atomic resume、同臂 resume 数值测试、tmux、独立 GPU worker、deadline admission |

每项输出 PASS/FAIL/BLOCKED、实际证据路径、失败原因，不得以 TODO 替代通过。基线完整训练结束后再次检查：P 448,000次、E 268,800次曝光，步数3500/2800，所有正式影子权重一致终点。每个 epoch 概念并不适用这里的有放回采样，报告 optimizer updates 与曝光。

### 9.3 产物与状态

```text
runs/r5_scratch_search/
  run_manifest.json
  assets.sha256 / source_manifest.json
  resolved_plan.json / queue_state.json
  init/P_step0.pt / E_G_step0.pt / E_D_step0.pt
  controls/V35_reference/...
  P00/... P07/... E00/... E06/...
    recipe.json / param_groups.json / init_sha.json
    train_progress.json / train_log.jsonl / random_digest.jsonl
    exposure.json / loss_gradient_stats.jsonl / adam_rms_trace.jsonl
    resume_latest.pt / resume_previous.pt / snapshots/...
    weights/online.pt / fixed_*.pt / ramp_*.pt
    weight_manifest.json
    eval/<ema>/<knob>/eval.json
  summary/
    training_times.csv / exposure_by_style.csv
    p_factorial_ci.json / matched_content_ci.json / ema_search.csv
    pareto_points.csv / joint_grid.json / per_target.csv
    selected_recipes.json / complete_results.json / REPORT.md
```

`PENDING / RUNNING / TRAINED / SCREENED / DONE / BLOCKED / FAILED / INCOMPLETE / NOT_EVALUATED` 分清训练完成、一级评测完成、计划规定的评价完成。每个权重/工作点有独立 status；未入围的其他 EMA 可标 `NOT_EVALUATED`，不计为失败或已完成全 EMA 测试。整队列不能因 worker退出就标 `COMPLETE`。成功验证所有计划必须项后才可记 COMPLETE，否则明确缺口。每份逐任务 evidence 校验 ID、数量、有限性、文件 hash、预处理及权重关联；不要沿用旧 `eval.json` 跳过逻辑而未核 hash。

最终报告必须回答：

1. 完整从头训练实际完成多少次、每核每臂训练/评测/初始化/IO 耗时、GPU峰值；每臂真实更新数与曝光；失败/未执行理由。
2. P 2×2 析因的主效应、交互及 CI；每派和 Pool C 曝光、ER/Uki质量取舍。修正是否采纳及为何，不假定偏差必然伤害质量。
3. LR、G/D 动量、Muon 的同初始化/同配方比较；逐层 RMS 标定和真实运行时间；不能用短时 loss 外推最终前沿。
4. EMA 固定 vs 预热、各 beta/online 的同训练轨迹质量；展示不同臂最佳 EMA 是否变化，未测候选明确标注。
5. 同 seed42原配方和 V35 的双重比较；完整实际测点、配对 CI、Same保真、错目标、四格组合。最终选型可为原版/局部新权重/候选待复核，不必强求全新胜者。
6. 提交可复现的配置、源码、manifest、逐任务统计及 checkpoint，不覆盖生产权重、不将研发 test750 宣称独立验证；胜出候选另交3060正式独立留出评测。

---

## 10. 机动预算与第二轮（不挤占本轮核心）

若 S0–S8 提前全部完成且有足够时间容纳完整训练及评价，以下依序选择单因素臂，仍从 seed42 step0 开始。仅允许实际剩余时间足够时执行，不为凑满墙钟而启动必然不完整的实验。

| 次序 | 候选 | 原配方/变更 | 科学问题 |
|---:|---|---|---|
| 1 | P08 | B*，AdamW β2 .99→.999 | 二阶矩时间尺度，区别于 EMA |
| 2 | E07 | E00，GAN最终权重 .05→.075 | 对抗纹理监督单变量 |
| 3 | P09 | U*，比例期望保持的 stratified6 | 在抽样期望不变下减少类计数方差 |
| 4 | P10 | B*，WD 1e-4→1e-3 | 正则化；先一个数量级 |
| 5 | E08 | E00，G WD 1.5e-4→1.5e-3 | 生成器正则化，D不变 |
| 6 | P11 | U*，SWD norm比例 .25→.125 | 低纹理梯度对照，和 P07 形成强度探索 |
| 7 | E09 | E00，强编辑 Huber 下限 .14→.08 或 .22（预先选一个） | 单步回归与画法梯度平衡 |
| 8 | 联合配方 | 仅组合已经显示局部收益的因素 | 重新从头训练验证组合，不做 checkpoint拼接微调 |

P5000 与 E4000 训练周期已移入本轮主计划，优先级高于 P07/E06；这些 μ优化器之外的附加损失臂只有两个周期臂完成并评价后，且实测预算能容纳完整训练与评价时才进入本轮。短周期 P2500/E2000 只在对应标准周期控制和长周期对照已完成、并剩余完整预算时才启动，否则登记下一轮。中间 checkpoint 的评价用于观察长周期轨迹，不等价于短周期余弦训练。若要隔离训练时长本身，可保留原3500/2800曲线的完整在线状态，从**该新臂自身**预注册尾段不中断地继续，但这是训练时长实验，不是本轮超参数热启动，需另行授权。若研究 time Jacobian，先审计高 t endpoint 梯度：$\partial\hat z_1/\partial v=(1-t)$（clamp 内），只能采用有界、单独的修正候选，不能把无界 `(1-t)^-1` 与 SWD 取样、权重同时混进 P07。

第二轮首选 seed43 原控制与胜出配方的独立完整复训，并固定已选择 EMA、推理调度、工作点；随后 Artist-Holdout-750 全量（由3060运行，不占4090研发机时）。seed43 不参与本轮筛选。若无新配方胜出 V35，本轮仍取得有价值的从头训练消融和 EMA/优化器负结果。

---

## 11. 引用、核验边界与审查结论

已核查仓库固定提交：`14f6251157be84ad12de2d5a42e02d789faf5d30`。

- [E-Core 训练与监督谱系](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/01_E_CORE.md)
- [P-Core 训练与真实配方](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/02_P_CORE.md)
- [P 训练主体与缺陷定位](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/train_common.py)
- [Stage C 调用配置](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/exp/v34_frontier/stage_c_capacity.py)
- [V35 锁定报告](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/archive/historical/v35/data/p8_final_report.json)
- [论文曲线聚合和来源](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance/protocol_comparison/comparison.json)
- [历史证据与调参边界](https://github.com/KiritoFD/WEAVE/blob/14f6251157be84ad12de2d5a42e02d789faf5d30/docs/performance-final/04_EVIDENCE_AND_TUNING.md)
- R4.1 实际耗时与实验性质：用户提供的 `R4_RECIPE_TUNING_20261130.md`，§1/§6/§7（完整报告中明确 continuation、热启动及失败项）。

审查裁决：采纳独立 RNG、多 EMA 分级评价、从完整 AdamW 轨迹标定 Muon；纠正固定/预热 EMA 混杂及错误预热公式、六桶等配额的期望偏移、Muon 严格因果归因过强的说法。P01/P02/P03 必须真正从头训练并分别控制因素，不能只跑两项联合修正。所有新阈值、Muon 动量/NS实现、ramp公式、追加臂与选型门属于本文明确提出的候选设计，不是历史验证过的最优值。当前没有直接访问4090机器、没有恢复 Git 未跟踪的原训练源码或缓存、没有实测多 EMA 或新评价吞吐、没有启动任务，也没有改仓库。恢复并通过 §9 的门禁后才能执行。

**最终执行合同：seed42，基础矩阵 7P+6E 全部 scratch；此外优先增加独立的 P5000 与 E4000 周期臂（总计最多 15 条核心训练轨迹），短周期只在对应基础控制已完成且预算允许后从 step0 启动。P2500/P3500/P5000 与 E2000/E2800/E4000 的余弦 horizon 各自完整设置；中间 checkpoint 是长周期轨迹快照，不冒充短周期余弦训练。训练周期优先于 P07/E06；仍按完整 test750 筛选并以 V35 Final 对照。**
