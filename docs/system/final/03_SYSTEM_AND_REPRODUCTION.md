# 双核系统、推理配方与复现契约

> **资产状态覆盖（2026-12-08）**：本文后文的missing条目保留为原审计快照；当前V18结构/latent缓存、V22 teacher pool及Pool C已存在，V20旧bank仍未确认可用，逐文件presence、SHA、schema和消费者以[当前资产清单](../../reproduction/ASSET_MANIFEST.md)为准，不能沿用旧missing判断当前复训能力。

本文记录论文采纳的闭集系统如何把 E、Conditioning、A3、P 和 S10B 接成两条路径。P 与 E 的训练细节见[01 E-Core](01_E_CORE.md)与[02 P-Core](02_P_CORE.md)；历史证据、未探索项和专家建议见[04 决策报告](04_EVIDENCE_AND_TUNING.md)。

## 1. 系统边界与单请求路径

```text
RGB source (512²)
  ├─ frozen art-finetuned A0 encoder → scaled latent z_s (4×64²)
  ├─ grayscale ConvNeXt-Tiny Stage-3 ┬→ Stiefel Q32 (32×16²)
  │                               └→ 4×4 scene route → target K8 / 417D
  ├─ structure c64, luminance layout Y16
  └─ target movement id
       └─ E-Core(z_s, c64, Q32, target, λ, ε) → z_E
            ├─ high-content: z_E ───────────────────────────┐
            └─ redraw: A3(z_E, target moments) → P-Core → z_P │
                                                             ↓
                                      S10B (PQC once) → RGB
```

- E-only 高内容输出不调用 P；E→A3→P 为更强重绘路径。模型参数不是每个请求都同时活跃参数的表示。
- 生成/解码参数：E11.131M+P44.541M+S10B10.658M=66.330M；再计A0编码34.16M与ConvNeXt Stage3 12.35M，**完整系统活跃组件参数账**为112.841M，A3无参数。这是两路径组件并集，不等于一次E-only请求或某个PyTorch进程实际常驻量。reference loader实例化整套AutoencoderKL并搬到设备，含未执行的decoder；实际显存与驻留参数应另测，不能由112.84M直接换算。
- 当前热权重与统计资产见[清理与保留清单](../../../cleanup.md)。本次已在本地核对 E/P/A0/S10/K8/A3 文件大小和 SHA256，精确值见第8节；没有从独立备份恢复或重跑 GPU 质量评测。

## 2. Conditioners：共享的是布局契约，不是所有训练目标

### 2.1 A0 潜变量与 Y16

现役前端是 `runs/a0/a0_encoder_only.pt`，metadata 来源 `WEAVE_VAE/runs_vae/A0/final_diffusers_vae`，为艺术数据微调 A0，**不是官方 SD0**。E/P 训练时读取历史 latent 缓存，当前生产输入用冻结 A0，不能因为 S10 支持官方 SD0 就把两套 encoder 当成同权重。

512×512 RGB01 先映射到 `[-1,1]`，经 A0 encoder 和 quant_conv，取 posterior **mean** 并乘 `0.18215`，得到 scaled latent `z_s ∈ R^(4×64×64)`；不采样 posterior，不再做额外 RMS 匹配。A0 编码活跃参数为 encoder 34,163,592 + quant_conv 72 = **34,163,664**。该文件还存有20参数的 post_quant_conv，但编码不执行它。加载器临时构造 AutoencoderKL 不表示它的原 decoder 参与系统。

`w_luma,b_luma` 将同一 latent 投影到64²亮度图，再经局部对比处理构造 `Y16`，供 P 16²瓶颈使用，定义见 [`project_latent_y16_lcn`](../../../exp/v20/slf_flow.py)。生产优先从 `runs/v35_final/cache/v35_tiny_tensors.pt` 取小张量；该文件本地存在，含投影和32维基，避免运行时读取大训练缓存。若它缺失，fallback 会读取 `runs/v18/cache/ccf_pool_cache.pt` 与 V32 Stiefel大缓存；当前本地前者缺失，因此只复制E/P权重不能保证运行。

`C64` 为四通道亮度 LCN5/LCN13/Sobel/Laplacian，完整数值在[01 §4](01_E_CORE.md)；训练从 S10 重建 RGB 提取，而生产从原始 RGB 提取。同一函数并不能证明输入域一致。A0/S10/结构条件应一起核对，不能用旧 SD0 的兼容实验替代现役 A0 的输入审计。

**旧 profiler 差异：** [`common.measure_e2e_speed_and_params`](../../../exp/v35_final/common.py) 曾直接编码 RGB01，且构造不同 C64；生产 [`pipeline._encode_a0`](../../../exp/deploy_v35/pipeline.py) 正确使用 `2*RGB01-1` 与统一结构函数。旧 profiler 的数值可作为该历史运行的计时证据，不能定义生产输入，更不能把它当成当前 RGB→RGB parity。A0 在 E/P 训练中冻结，没有本次联合微调；原 A0 预训练的完整 optimizer/数据轨迹未由这个 encoder-only 文件交付，不能补造其学习率或步数。

P 训练里的 Pool C `Y16` 特别来自 `pool_C['y_64']`（反向配对的合成源图），而同批 `z1`/Q32/风格统计来自真实目标画作。它不是“所有 P 条件都从真实目标图像逐像素一一对应”的监督。

### 2.2 Stiefel Q32

当前部署特征不是 DINO：RGB 转 BT.601 灰度，重复为三通道并双线性缩放到 256²，以 ImageNet mean/std 归一化，冻结 ConvNeXt-Tiny `features[:6]` 得 384×16×16；沿空间做每通道标准化、通道方向归一化至 `sqrt(384)`、空间去均值。训练集拟合的 384×32 基 `W` 将其投影到 32×256，实际极分解由 FP32 thin SVD `U @ Vh × 16` 得 Q32。`Q Qᵀ/256` 的目标是 I。

拟合实际从4,400张训练画作的384维token展平后按 `[::12]` 抽样，减训练token均值，经 FP32 SVD取前32个右奇异向量。holdout/test只投影，不参与拟合。灰度与417-D风格特征在资产构建时从 S10 重建图提取，batch32，缓存Q32和灰度特征为FP16，线性基为FP32。ConvNeXt加载离线 ImageNet `convnext_tiny-983f1562.pth`，不在 E/P 训练中更新；完整模型权重文件含未执行层，活跃 Stage-3参数才计入12.35M条件编码成本。实现见 [`build_cnx_assets.py`](../../../exp/v32_nodino/build_cnx_assets.py)、[`cnx_layout.py`](../../../exp/v32_nodino/cnx_layout.py)。

审计边界：当前函数在近秩亏时没有显式奇异值 floor；论文文字写了 `δ=1e-6` 奇异值下限，属论文与实现的差异。满行秩时 `UVh` 是标准极因子；秩亏时 SVD 返回的零空间补全可能不唯一，不能把所有退化输入的空间去均值/唯一性也当成定理。不要在新实现中自行加 clamp 后宣称与原系统 bit-identical，应比较有限性、正交误差和图像指标。生产 optimized profile 的 Newton–Schulz近似是独立工程替换，不能混入 reference 配方的FP32 SVD定义。

对一般模型调用，Q32 的主干形状是 32×16×16；P 的中心注入在16×16瓶颈。部分 profile/旧摘要把这一特征称作“DINO”是遗留命名，不应据此误认当前 extractor。反过来，“Zero-DINO”也不代表全部教师与索引资产历史上从未用过 DINO，见下方来源边界。

### 2.3 K8 / 417-D 目标画法原型

风格描述子拼接 Oklab颜色统计27维、Haar能量6维、RGB ConvNeXt Stage-3 全局均值384维。Oklab27包括 mean3/std3/covariance6/quantile15；Haar6是**两级×每级3个高频band**，能量除第二级LL方差（floor `1e-5`），加 `1e-5` 后取log，不是论文的“3-level6D”。P银行用全部4,400张 raw417 的训练均值/std标准化，std floor `.01`，缓存 `norm_417_all`。E的5×417统计则另用每派64张、共320张拟合标准化并平均，不能混用两套归一化；详见[01 §4.3](01_E_CORE.md)。

每派继承180个core索引，将标准化417向量L2归一化后做球面k-means，K=8、35迭代、seed=`SEED_V32+sid`，按簇平均得到 `sub_raw417`。空簇fallback取全core。场景描述从灰度Stage-3的16²图做4×4池化到4²，展平为6144维并L2归一化；每簇场景质心再归一化，保存FP16。源场景描述与目标派八个质心点积，argmax选模式，返回该簇**未再次L2归一化的标准化417均值**，随后由P模型 `normalize_u=True` 处理。K8路由用源场景和目标movement ID，不使用测试时任意参考画布patch Value。

K=8 并非普适最优或全局聚类最优：历史 K1/K4/K8 只支持多个子模态的效用；当前训练/评测继承的 `core_idx_per_style` 来自 `runs/v20/cache/core_knn_bank.pt`。上游 V20 核心索引曾使用 DINO moments 与 learned fiber purity，Pool C 构建亦有 DINO 路线。准确边界是：当前 E/P 活动前向与在线损失不调用 DINO features/loss，部署条件用 ConvNeXt；**V22教师监督和V20 core/Pool C资产具有DINO历史血缘**。本次证据不支持把这一血缘归给A0训练，不能仅由A0名称推定其具体监督。

## 3. A3：训练以外、推理中零参数的目标先验匹配

定义 `P_Y = u_Y u_Yᵀ` 为 VAE latent 四通道的秩一亮度方向，`P_C=I-P_Y`。对 E 输出先分解 `P_Y z_E = L_low + L_high`，`L_low` 为 19×19、sigma=4.5 的可分离 Gaussian 低通；保留 `L_high`。

在亮度标量方向上，将 `L_low` 的图内均值和空间标准差仿射映射到目标 movement 的训练统计；在 `P_C z_E` 上同样匹配目标通道均值和图内空间标准差，并重新投回 `P_C`。源std floor `1e-4`，`unbiased=False`；亮度主方向由 `P_Y` SVD取第一向量，最大绝对分量固定为正，避免符号任意性。最终 `z_A3 = z_E + α_y ΔL_low + α_c ΔP_C`，论文采纳 `α_y=α_c=1.0`。

这些矩按五个**movement**计算，每派180个训练core，**不按K8路由簇计算**。目标均值是所有core图空间均值的平均；目标std是每张图的空间std再平均，不是跨作品方差。缓存形状为 `mu_low_1d/std_low_1d:[5,1,1,1]`、`mu_c/std_c:[5,4,1,1]`，运行按 `tid` 索引。A3无可学习权重/优化器，P6已实测 `tau0=0` 分支不因A3改变起点；C2 checkpoint `analytic_mode=A0`，未用A3 bridge训练，A3只在冻结后推理应用。实现见 [`stage_a_startpoint.py`](../../../exp/v34_frontier/stage_a_startpoint.py)。

证据与限制：V35 P1 同44M P下 A3 相对 E draft，在 `s=.85` 提升 CSD Top-1 +3.33pp、DINO-S +.0089；`s=1.00` 提升+2.83pp、DINO-S +.0086（CI `[.0066,.0104]`）。内容/色彩工作点同步改变，且 A3 对照没有证明 RGB视觉交界平滑。A3 与 decoder 的数值契约均对 scaled latent 生效；`α` 对应 test750 的最终 full-run calibration 有泄露边界，见第7节。

## 4. 推理工作点完整表

下表是当前源码链 `phase2_tune.default_knob_schedule` → `train_common.schedule_for_v34` → `v35_final.common.make_v35_schedule` 的返回值，已经应用最终 `ws_mul=1,wc_mul=1.2,dtau0=-.05`。推理knob `s`、E的λ、噪声混合 `tau0` 不是相同量；名义steps统一为6。

| s | E draft λ | 最终 tau0（已含−.05） | ws | wc | wsp | rescale φ | γ | layout scale |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| .50 | .450 | .8700 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .60 | .500 | .8450 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .65 | .550 | .8200 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .68 | .580 | .8095 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .70 | .600 | .8025 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .72 | .620 | .7955 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .75 | .650 | .7850 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| .85 | .750 | .7400 | 3.500 | 3.600 | 1.925 | 0 | 1.000 | .920 |
| 1.00 | .900 | .5850 | 2.508 | 2.460 | 1.500 | 0 | 1.000 | .793 |
| 1.05 | .750 | .5600 | 2.650 | 2.400 | 1.600 | 0 | 1.000 | .772 |
| 1.15 | .750 | .4640 | 3.130 | 2.136 | 1.960 | 0 | .920 | .730 |
| 1.25 | 1.000 | .4500 | 3.610 | 1.872 | 2.320 | .508 | .840 | .687 |
| 1.30 | .750 | .3200 | 3.850 | 1.740 | 2.500 | .520 | .800 | .665 |
| 1.35 | .750 | .2275 | 4.288 | 1.530 | 3.012 | .510 | .662 | .644 |
| 1.50 | 1.000 | .3100 | 5.600 | .900 | 4.550 | .480 | .250 | .580 |

数值核对用源码函数的CPU计算，不启动模型推理。E→P s=1.5 的 V34 `tau0=.36` 经校准为 `.31`，仍依赖E/A3草稿；`tau0=0` 是P8纯噪诊断，另有显式override。

**连续性限制：** 基础CFG系数分段线性插值，但V34在 `abs(s-anchor)<.03` 内覆盖草稿λ/τ₀，未命中时λ回落到 `.75`；V35另外插值 `.50–.75` 的λ/τ₀。因此最终映射不在全区间全局光滑，也不能只对表格相邻行线性插值。例如s1.25与1.30的λ不同，非锚点的表现不能从已测19档推定。`s<=0`虽然schedule返回恒等标记，实际生产 `run_e_to_p` 在ensure P加载后执行A0→S10重建，不调用E/P前向；`run_e_only(lam<=0)`才直接返回clamp后的原RGB。重建恒等与像素恒等必须分开。

## 5. P 推理：四分支 CFG 与 DPM-2M 计数

每次 `_vel` 形成四种条件支路：

| 符号 | style drop | content drop | 含义 |
|---|---|---|---|
| `v_sc` | 否 | 否 | style + content |
| `v_s0` | 否 | 是 | style only |
| `v_0c` | 是 | 否 | content only |
| `v_00` | 是 | 是 | unconditional |

合成：`v = v00 + wc*(v0c-v00) + ws_j*(vsc-v0c) + wsp_eff*(vs0-v00)`。随积分进度 `g=clip((progress-.35)/.35,0,1)`，`ws_j=ws-.6g`、`wsp_eff=wsp*(.4+.6g)`。如 `rescale_phi>0`，将 CFG 合成向量标准差朝 `v_sc` 标准差按 φ 拉回。四分支以4B拼批。

`integrate_v33_trajectory(... solver='dpm2m', steps=6)` 的首步因没有 `prev_v` 使用 midpoint 两次速度评估，余下五步每步一次，合计7次4B批前向 = 28单分支等价 P 条件评估。再加 E 草稿1次，完整 flow-model conditional-equivalent evaluation 是29；这是统计口径，不是29次独立kernel launch，也不等于29个solver时间步。论文摘要里的 nominal 6 / 28+1 应以此解释。历史 P8 JSON `e2e_nfe=25` 字段是过期元数据，当前代码控制流为权威。

当前 `s=1.50` 初态为 `z_tau0=.69epsilon+.31z_A3`，不能省略E并宣称同路径。正强度下显式 `tau0_override=0` 的生产分支已令 `ze/ze_s=None` 并跳过E/A3；初态与草稿无关，仍执行A0/条件提取和P，需单独记调用数与计时。P所谓“不用64²/32²源skip”指无直接源结构条件skip，网络对当前 `z_tau` 仍有内部编码/解码skip，不能把内部生成特征误写成全部删掉。

**数值/噪声复现：** reference默认A0 BF16、ConvNeXt/E FP32、P权重FP32且forward BF16 autocast、S10 FP16，Q32极分解FP32。原V35 test750由CPU generator `EVAL_SEED=20261185` 按冻结任务顺序生成整批epsilon；跨臂复用，E草稿缓存转CPU FP16后重载。生产API显式接收caller的epsilon，部署parity则用 [`make_deterministic_eps(task_id,seed=42)`](../../../exp/deploy_v35/parity.py) 的task-ID hash噪声，且在线草稿不自动经过该历史FP16缓存。比较原研究分数与部署分数时应锁定或披露这些差异，不能只看权重hash相同就宣称逐位同轨迹。

## 6. Decoder 输入契约是图像质量的一部分

S10B 与 `s10_p5_lowlr/decoder.pt` 同一模型，含剪枝 Decoder + post_quant_conv。`src.utils.decode_s10` 接收项目 scaled latent：`z_scaled = encoder_mean * 0.18215`，内部恰好一次反缩放后通过 StudentDecoder 一次应用 checkpoint 内 PQC。以下必须满足：

1. 当前RGB到RGB：用冻结艺术微调A0 Encoder posterior mean×0.18215，走 `decode_s10`。官方SD0只属于已有兼容实验或显式更换Encoder的对照。
2. `decode_s10` 内部已管反缩放和PQConv；不额外除0.18215，也不手动再套PQC。
3. Standalone `deliver/checkpoints/s10b_standalone/decoder.py` 的输入为未缩放 posterior mean，PQC仅一次，输出约 `[-1,1]` RGB；这与 repository wrapper 的 latent convention 不同。
4. 禁止把原 AutoencoderKL `.decode()` 当成 S10B；它走原 Decoder，并可能遗漏或重复接口层。

S10B 是 Taylor channel pruning `[64,128,192,256]` forward widths 后真实图 `L1 + 0.5·LPIPS(AlexNet,512px)` 恢复。**参数差值已解释：** checkpoint metadata的10,657,923只计decoder body；4→4的1×1 PQC含16权重+4bias=20，总10,657,943。完整系统112,841,407参数，其中 E+P+S10B=66,329,743，A0 encode活跃34,163,664，ConvNeXt活跃12,348,000。参数统计应按执行层，不能把AutoencoderKL临时构造的未用decoder算进A0编码成本。

### 6.1 剪枝与重要性计算：恢复前的来源

原模型是A0 decoder，forward宽度 `[128,256,512,512]`，body约49.49M。S10 forward宽度 `[64,128,192,256]`，decoder执行流反转为256/192/128/64；每流用同一组选中通道索引，使残差、GN与attention维数一致。`layers_per_block=2,norm_groups=32`，PQC不剪枝，保留并随student训练。

[`taylor_importance`](../../../tools/vae_suite/decoder_prune.py) 的实际标定目标为 `mean(sqrt((rgb_pred-rgb_gt)^2+1e-6)) + .5*HaarHF`；HaarHF是**三级RGB Haar**各LH/HL/HH差值L1除目标band绝对均值+`1e-6`后求和。此三级Haar只用于剪枝重要性，与417-D描述子的两级Haar不同。BF16 forward，逐batch清梯度，按conv输出通道累加 `abs(sum(W*dW))`，norm亦累计对应分量；每流top-k后排序，复制conv/norm/linear对应输入输出索引。不是直接截前K通道。

候选校准图默认128、numpy采样seed0，但helper默认 `n_batches=8,bs=2`，实际只反传前 **16** 张候选。当前trainer调用显式传 `pre=pqc_a0`，保证单次PQC；旧 [`decoder_build_s10.py`](../../../tools/vae_suite/decoder_build_s10.py) 调用未传pre，不能把该独立builder直接当作无缺陷的复现命令。历史“128张Taylor”描述的是候选池规模，原权重实际重要性张量及调用参数须随交接保留，不能从候选规模猜使用数量。原宽度重建的bit-exact sanity是历史接口验收；本次未重新执行。

### 6.2 现役 S10 的四段实际训练链

权威历史记录：S10全流程（历史资料当前checkout缺失：`../archive/historical/vae/01_S10_TRAINING_FULL.md`）。阶段叫P1/P0/P2/P3，目录名却为p1/p3/p4/p5，不按目录数字自行推断时间顺序。

| 实际阶段 / checkpoint目录 | 初始化和数据 | 实际updates / 代码预算 | 峰值LR | Loss | 历史评测 L1 / LPIPS / CSD Keep |
|---|---|---:|---:|---|---|
| Taylor零步 | A0继承通道 | 0 | — | 标定目标见上 | L1≈.5568 |
| P1 `s10_p1_l1` | 剪枝权重；12,991早期缓存，含污染 | 1000 / 1200 | 1e-4 | L1 | .06586 / .390 / .608 |
| P0 `s10_p3_lpips512` | P1；同早期13k | 600 / 600 | 2e-5 | L1+.5LPIPS512 | .07202 / .1099 / .8484 |
| P2 `s10_p4_full` | P0；78,661干净训练池 | 1400 / 8000 | 3e-5 | L1+.5LPIPS512 | .06859 / .0862 / .8710 |
| P3 `s10_p5_lowlr` | P2；78,661干净训练池 | 400 / 1200 | 1e-5 | L1+.5LPIPS512 | .06829 / .0851 / .8713 |

这里后三项是阶段选择/holdout历史读数，不与独立test256混写。训练最终导出metadata `stage=s10_p5_lowlr,best_sel=.08514`，不是重新训练的SD0 C0/C1权重。

| 超参数 / 机制 | 源码及实际边界 |
|---|---|
| 数据与latent | A0 posterior mean未缩放latent缓存；RGB GT `[-1,1]`，512²；latent4×64²；无新encoder梯度 |
| 优化器 | 每阶段新AdamW，betas(.9,.99)、weight_decay1e-4；decoder body与PQC均训练 |
| LR | `min(1,(s+1)/20) * [.1+.9*.5*(1+cos(pi*min(1,s/stage_budget)))] * peak_lr`；20warmup，余弦地板10%；按计划预算计算，早停不会压缩曲线 |
| batch | 目标64，auto probe micro候选24/16/12/8/6/4/2，`accum=max(1,64//micro)`；所以默认probe可能实际24×2=48或12×5=60，**不能保证exact64**；历史报告写effective64，原run日志的micro/accum是实际权威 |
| 精度 / 编译 | BF16 forward，LPIPS使用输出与GT512²，clip_grad_norm1；默认compile1，静态形状；loader shuffle、drop_last、num_workers4；CLI seed默认42，未从final文件恢复各阶段seed |
| EMA / 导出 | EMAβ=.999维护，但holdout评测的是**online dec**，best_state复制online；最后reload best_state再导出。S10Final不能写成EMA best |
| checkpoint选择 | 恢复段选L1；感知段选LPIPS且 `L1<=max(L_prune*1.15,.075)`；没有通过者fallback final |
| 评测频率 / 覆盖 | 每100updates及最终；`holdout_eval`默认取n=200，bs4。历史报告提2,048 holdout池，不表示每个选择检查评了全部2,048；需区分池大小、在线选择覆盖和独立全量验收 |
| L1早停 | 至少三检查，最近两段相对提升各<1%，且剪枝与A0的L1 gap恢复≥70% |
| 感知早停 | 最近4检查的首末差 `abs(ΔLPIPS)<.002` 且 `abs(ΔCSD)<.005`；非逐个相邻差同时满足。CSD是heldout judge，不参与反传 |
| 恢复能力 | partial save位于100步评测分支内且检查 `upd%250==0`，通常实际每500步触发；导出只含body/PQC/meta，不含optimizer/RNG；不是完整resume |

**损失边界：** 最终恢复训练不用教师蒸馏、HF loss、CSD/DINO/CLIP loss或KL；LPIPS AlexNet冻结，L1+.5LPIPS在512原分辨率执行。剪枝标定有HaarHF不意味着恢复loss也有HF。历史256px LPIPS 500步对512读数只改善约4.6%，512px则把 .390推到约.110，因此选择512有直接尺度证据。

**现存脚本不能独立保证原链重放：** `--init-from`加载decoder body和宽度，未加载该checkpoint的PQC，而wrapper仍引用最初A0 PQC。同进程多阶段会保留已更新PQC，分进程继承可能重置它；复训前必须明确PQC初始化并记录hash。另外默认 `--stages` 含已不在STAGES里的 `s10_p2_lpips` 名称。报告不提供会静默跳过感知段或改变PQC的“一键复训”命令。历史脚本中的服务器绝对路径也须改为明确资产配置，不能假定clone即运行。

### 6.3 数据污染、验收目标和后续未采纳变体

早期manifest102,255行，dataset只排val却未按in_train过滤，100,207训练条目中21,546属于非训练集；12,991缓存里2,640张污染（20.3%）。后来修复为 `in_train=True` 且排val，重建78,661 clean pool，2,048 holdout排除在训练之外。**最终模型继承了早期污染阶段**，不能声称全历史监督从未接触非训练作品；历史指定holdout未进入早期训练，不等于所有后续研究评测图都已经审计无祖先重叠。

独立test256最终为PSNR26.83、SSIM.7564、L1.06727、LPIPS512 .0926、CSD Keep .8535、HF corrL0 .4279。目标L1≤.075、LPIPS≤.10通过，CSD≥.90未通过而接受。oldS10相比A0重建的LPIPS .0926 vs .0784、CSD .8535 vs .9155有代价；不能把下游目标分类受益解释成重建全面支配。

后来的官方SD0重新编码/Cold-SD0/Warm-A0、C0 Haar恢复、C1响应蒸馏是**不同研究权重**。C0/C1重建LPIPS .08588/.08504优于旧S10，但下游Q2A/Oracle未超旧S10；P9最新固定latent也支持S10作为当前闭集输出选择，详细见[04 §4.3](04_EVIDENCE_AND_TUNING.md)。S10B只是旧权重自包含包装，PQC/decoder body相同，独立导出实证（历史资料当前checkout缺失：`../archive/historical/vae/10_S10B_FINAL.md`）与现役A0的选择属于不同实验。

历史A0/S10输入LPIPS梯度cos≈.1946，仅说明该输入/损失下梯度对齐有限，不能扩张为所有Jacobian不匹配；P训练已经使用S10的梯度定义其目标，不能再按旧A0代理标准否定这一训练。若更换decoder并继续训练，应将重建、响应和生成前沿分开验证。

## 7. 数据泄漏与外部效度风险

- 训练 P 中随机时间 `tau~U(0,1)` 的 noise-to-data FM 与部署时更复杂的起点/CFG/时间 schedule 分离；P 的 test750曾参与校准与最终报告，不能宣称是盲测调参。
- A3亮度/色度目标矩**仅由训练集每派180张core拟合**；test750参与的是A3变体/alpha系数及部分闭集选型，不是把测试画作混入目标矩拟合。P6明确使用train-side `train_calib_300` 做旋钮扫描，但这不抹掉前期test feedback。
- Holdout-750 与训练/测试无作品重叠，但已知146/150源图、143/150参考图对应画家训练中出现过；不是 painter-disjoint OOD。P8 s085 holdout两个训练种子 C=.6831/.6819、S=.5324/.5333、Top-1=58.50/58.17% 能证明作品层面的重复性证据，不能证明未见画家泛化。
- 对外发布前应增加 artist-disjoint 或 collection/time-disjoint 数据，并冻结只读校准集、开发集和最终评测集。一个图像级随机划分不能替代画家隔离。
- 论文使用 `Zero-DINO` 的核心语义为最终活动 generator 与当前部署 conditioning 不调用 DINO。E 的教师 target 继承自 V22 Peak1500 + P1；teacher 配对/筛选存在 DINO feature 历史血缘。因此严谨外部措辞应陈述“无 DINO 测试期依赖，且最终 student active forward 不用 DINO feature”，而不是“该系统所有训练监督和资产从未接触 DINO”。
- P8 wrong-target 控制在 s085 Top-1 .5783→.0150，显示五类闭集条件使用，但它不表示开放式任意参考迁移能力。

## 8. 本地复现和实际交接

当前工作区中核心训练文件存在：[E trainer](../../../exp/v32_nodino/train_ecore_nodino.py)、[P trainer](../../../exp/v34_frontier/train_common.py)、[模型](../../../exp/v29_biglittle/pcore_model.py)、[Q32资产生成](../../../exp/v32_nodino/build_cnx_assets.py)、[最终校准/评测](../../../exp/v35_final)。部分组件旧 README 所说源码缺失与当前工作树不符；但源代码存在不等于缓存、VAE、WikiArt manifest、原随机种子及中间权重完整。

### 8.1 本地核对的权重与统计资产

以下SHA256为本次在本地磁盘核对的文件hash，不是张量hash，也不是GPU重新验收。大小用bytes，避免MB/MiB混淆。

| 部件 / 实际路径 | 大小bytes | SHA256 |
|---|---:|---|
| E `runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` | 44,586,942 | `9e226f6f8d1fc82f5aaf4d0f74954447008355f58b50080171fc89f4283535dc` |
| P `runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` | 178,204,478 | `50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c` |
| S10 `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | 42,682,134 | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d` |
| A0 `runs/a0/a0_encoder_only.pt` | 136,691,814 | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee` |
| K8 `runs/v32_nodino/cache/k8_cnx417_bank.pt` | 5,552,862 | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` |
| A3 `runs/v34_frontier/cache/v34_analytic_priors.pt` | 3,208 | `ae88d1423af9643dcaf779a46c848c2cecb6260f86021d776a79590667af0571` |

Stiefel大缓存本地存在，1,101,876,204bytes，`W_stiefel_cnx:384×32`；本次未对该1.1GB文件重算hash。`runs/v35_final/cache/v35_tiny_tensors.pt` 和test750结构缓存存在；打包仍应纳入独立hash及来源。E step2800/P step3500与EMA键、模型构型和参数数已CPU读取核对，不能称为GPU加载推理验证。C2原run44.34min/peak7.248GiB；后续V35重训41.5min/约18.95GiB不同run不能覆盖原manifest。

### 8.2 当前缺失的原始训练资产

已检查下列路径，本地**不存在**：

| 缺失路径 | 影响 |
|---|---|
| `runs/v18/cache/ccf_pool_cache.pt` | train4400 latent/sid/C64/Y投影、原ID顺序不可直接重放 |
| `runs/v19/cache/v19_foundation.pt` | 上游latent投影/风格fiber和教师基础来源未齐 |
| `runs/v20/cache/core_knn_bank.pt` | core180/派索引血缘无法从原缓存复查；部分索引已保存在现有K8银行 |
| `runs/v28_unified/pools/pool_V22_clean.pt` | E的7500行一致teacher targets缺失 |
| `runs/v28_unified/pools/pool_C.pt` | P的real target/synthetic Y16/real_idx跨作品池缺失 |

这不证明远端或冷备份没有；本次未扫描远端，不把历史SSH快照写成实时可用性。当前V29/V32核心文件存在但被gitignore，正式交接需显式纳入源码包，不能只给一个Git commit。复训前至少补齐：

- train_4400 latent/结构与原始ID manifest，V22 clean teacher pair pool，Pool C 真实目标latent/合成 Y16/`real_idx` 和版本哈希；
- 艺术微调A0 encoder与ConvNeXt权重版本，V32 Stiefel基、K8银行、两套417-D归一化统计、P_Y/P_C/A3先验、luma projection；
- E老师缓存及精确 target generation 配置、P optimizer/online/EMA/RNG/sampler resume；
- 解码器和referee checkpoint、test750/holdout/task IDs、环境版本与硬件上实际速度日志。

### 8.3 本次审阅的关键源码指纹

核查基准HEAD为 `b6fd826abe02a07653f4241526f08253b07366b5`，以下是**本地工作树实际文件字节**的SHA256；不声称这些都是训练时原始版本。V28/V29/V32部分文件被gitignore，引用链接方便本机审阅，但Git文档提交不会自动把这些源码收入仓库。专家复现时应另收源码快照并核对指纹；本报告把这个缺口明示，不把commit号当成完整源码包。

| 关键源码 | 本次审阅SHA256 |
|---|---|
| `exp/v32_nodino/train_ecore_nodino.py` | `50c5411bb8ca53cd9059d45ab74b68d4797844f74f649890480bb7a6dffa45c1` |
| `exp/v28_unified/student_models.py` | `412d8e69118430fd36db5ba1fb3d8f0cb6f19555454d83ce71684097cbaa00cf` |
| `exp/v28_unified/teacher_routes.py` | `9a1ad01b6e6592c7460804181b3327c1d63861cd32d8a7d848fc3e643e2a6fed` |
| `exp/v32_nodino/build_cnx_assets.py` | `c222f9118c17e737ca5acf0757d0340ffaf09617ef770b0cf8686e8985cdd76a` |
| `exp/v32_nodino/cnx_layout.py` | `3e1149e3640ccd132ad000f809e4839e3fd5549ea8ef114276d886be0cae4d21` |
| `exp/v29_biglittle/pcore_model.py` | `07ad74218ee7907eaebae5bd039e352ad7151a87ba67ea5b1892fb2e00d86f5e` |
| `exp/v34_frontier/train_common.py` | `a798426384916da0b9cf342e6bf74870084c3d6620dd43b9f00c3f2564733a00` |
| `exp/v35_final/common.py` | `42783692a59e9e88b8a32fad5b77291834aa9594eb782f80362c262d25e66b05` |
| `exp/v33_semantic_control/models.py` | `4c2c79b85981d14b946fd7eeb4114da3f39bf098fe3900f5c9a29aad3b79cc82` |
| `tools/vae_suite/decoder_train.py` | `edec284ad9a169a9d275b9ea1518a5c95a0e24eb7adf9143e44578282dd9110c` |
| `exp/deploy_v35/pipeline.py` | `9c5b17b8a975976ef7d38774f05c22c3e18b8f09974dd9d4fe7ea56cb3145cb4` |

### 8.4 最短交接与核验顺序

1. **资产层：** 先按上表恢复缺失pool、ID/artist/split manifests与teacher来源；确认索引范围、shape、hash和scaled latent约定。优先复用已有缓存，不重新生成750图。
2. **代码层：** 保留 [`train_ecore_nodino.py`](../../../exp/v32_nodino/train_ecore_nodino.py)、[`train_common.py`](../../../exp/v34_frontier/train_common.py)、依赖的V18/V19/V20/V21/V22/V28/V29/V32源码快照和Python/torch/diffusers/torchvision版本；所有默认参数与实际run覆盖分开记录。训练数值参考01/02，不沿用旧V28/Wdim96参数。
3. **加载层：** E/P EMA strict load、shape/参数/有限性；S10 body+PQC；A0 encoder+quant_conv。CPU核验不等于完整GPU图像指标。
4. **生产层：** [`CleaveDeployPipeline`](../../../exp/deploy_v35/pipeline.py) `profile=reference`，E-only用 `load_pcore=False` 与 `run_e_only`，重绘用 `run_e_to_p`；输入RGB01、target整数、明确epsilon、固定schedule。不绕过入口用旧profile dummy C64。
5. **训练层：** 新run保存online/EMA/optimizer/scheduler/RNG/采样状态与完整manifest；锁定micro分块。P的masked Yloss按micro归一化，改micro不是严格训练等价优化；S10分进程继承必须额外恢复PQC。先完成最小加载/接线核验，才进入新的正式训练。
6. **决策层：** 独立train-only校准决定候选，完整test750/holdout作最后验收；实测点按项目协议进入Pareto图，不用smoke宣告质量。调参顺序见[04 §7](04_EVIDENCE_AND_TUNING.md)。

工程optimized/fast/TRT/enc20/CFG学生是另行验证的部署候选；本报告锁定的论文基础模型仍为原A0/E/P/S10权重。已验证部署边界见[优化结果](../optimization/RESULTS.md)，不能把训练侧latent校准或局部速度探针当成全量质量采纳条件。

本报告是核查过的源码、原始结果和资产清单交接。当前核心权重可用，完整复训池缺失，尚不能称为单机clone后一键重现的训练包；这项限制与“配方已整理完成”分别陈述。
