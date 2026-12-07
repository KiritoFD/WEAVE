# CLEAVE Architecture, Theory & Design Reflections

> **历史专题状态（2026-12-08）**：本目录保留原始架构论述与设计复盘。现役入口为[系统架构](../architecture/README.md)、[模型组件](../model/README.md)、[方法](../method/README.md)与[理论边界](../theory/README.md)；训练配方以[Final 训练合同](../system/TRAINING_RECIPE.md)和[当前消融合同](../ablation/training_contract.md)为准。下文“zero SWD / Drop”描述特定研究配方，不能覆盖仍包含 SWD 的生产 E/P 训练配方；“Source-Lock inequality”和“Stage-Asymmetric Capacity Law”等论述应按理论边界区分数学不变量、经验解释与未验证假说。历史数字保留原协议，不替代[当前消融验收结论](../ablation/conclusions.md)。

> **Purpose**: This directory (`docs/Arch/`) is the dedicated architectural and theoretical treatise for **CLEAVE** (*Selective Information Filtering with Specialized Dual-Core Transport*). It strips away ablated/obsolete branches (pixel-space SWD, dense 32×32 adapters, 1-branch CFG distillation, encoder pruning `enc20`, online DINOv2) and articulates the four core design wins that make CLEAVE work across WikiArt closed-set transfer and zero-overlap Chinese Shan-shui generalization.

### Dedicated Chapters
| Chapter | Scope |
| :--- | :--- |
| **[01. Model Architecture & Tensor Contracts](01_MODEL_ARCHITECTURE.md)** | Parameter budget (`66.33M` core / `112.84M` resident), exact tensor shapes & code map (`src/model/`), E-Core / A3 / P-Core / S10B contracts |
| **[02. Theory & Selective Information Filtering](02_THEORY_AND_FILTERING.md)** | Proposition 1 (Stiefel `Q₃₂` Gram neutralization), Proposition 2 (Source-Lock inequality & `E→A3` break), Proposition 3 (Stage-Asymmetric Capacity Law) |
| **[03. Design Reflections & Pruned Ideas](03_DESIGN_REFLECTIONS.md)** | Style Pre-Baking vs. Online Reference Diffusion, evidence-driven simplification ledger (zero SWD / zero DINO), Chinese Shan-shui lessons & open frontiers |
| **Related Manuscripts** | [ICME 2027 English Paper (6 pages)](../icme2027/paper.tex) · [简洁中文论文（本质版）](../presentation/CLEAVE_TECHNICAL_REPORT_CN.md) |

---

## 1. Core Thesis: Selective Information Filtering

Traditional style transfer frameworks treat model capacity as a monotonic knob: either add parameters and attention layers to capture richer brushstrokes, or compress networks to gain speed. Our experiments demonstrate that **capacity is neither uniformly helpful nor uniformly harmful—what matters is which information channels are amplified versus blocked**.

Specifically, latent style transfer suffers from three structural failure modes when information channels are left unfiltered:

1. **Second-Order Source Style Leakage in Conditioning**: Standard spatial feature maps (even grayscale or diagonally whitened ConvNeXt/DINO features) encode texture cadence in off-diagonal channel correlations ($Z Z^\top / N$). Downstream generators exploit this statistical fingerprint to reconstruct the *source* style rather than obeying the target style condition.
2. **High-$\tau_0$ Posterior Concentration (Source-Lock) Along the Flow Trajectory**: In SDEdit-style initialization $z_{\tau_0} = (1-\tau_0)\epsilon + \tau_0 z_s$ over a flow matching model trained on self-paired paintings, starting near $z_s$ places the trajectory inside the Gaussian likelihood basin of the source movement whenever cross-style distance $\Delta_{s\to t}(z_s)$ is large. Increasing generator capacity merely sharpens reconstruction back into $y_s$.
3. **Natural-Image High-Frequency Priors in Full-Capacity Decoders**: Full SD-VAE decoders ($49.49\text{M}$) carry strong photographic/natural-image texture priors that pull edited latents back toward natural sharpness or source-like micro-textures, attenuating painterly abstraction.

**CLEAVE resolves these via three surgical filters** across a **$66.33\text{M}$** generative+decoding core (**$112.84\text{M}$** full resident system including shared frozen encoders):

```text
RGB Source x_s (512×512)
  │
  ├─► Frozen A0 Encoder (34.16M) ────────────────► Scaled Latent z_s (4×64×64)
  ├─► Multi-Scale Luma C64 (0M) & Y16 (0M)
  └─► Frozen ConvNeXt-S3 Gray (12.35M) ─► Filter I: Stiefel Q32 (32×16×16) + K8 Bank Routing
                                                │
       ┌────────────────────────────────────────┴────────────────────────────────────────┐
       ▼ [High-Content Regime: λ ≤ 0.75]                                                 ▼ [Painterly Redraw Regime]
  E-Core (11.13M, 1-NFE)                                                        E-Core Draft z_E ─► Analytic A3 (0M)
  • Gated 64² skips (exact λ=0 identity)                                          • Orthogonal L_low + P_C alignment
  • 0 P-Core invocations                                                          • Breaks Source-Lock (+49pp Top-1)
       │                                                                                 │
       │                                                                                 ▼
       │                                                                        P-Core (44.54M, 6 nom. steps)
       │                                                                        • Drops 64²/32² skips (16×16 only)
       │                                                                        • 4-branch decoupled CFG + DPM-2M
       └────────────────────────────────────────┬────────────────────────────────────────┘
                                                ▼
                                   Filter III: S10B Decoder (10.66M)
                                   • 78.5% Taylor channel pruning
                                   • +7.3 to +12.2pp Top-1 at 3.43× decode speed
                                                ▼
                                          Output x̂ (512×512)
```

---

## 2. Mathematical Formulation & Component Architecture

### 2.1 Filter I: Conditioning-Space Filtering via Stiefel Polar Quotient ($Q_{32}^{\mathrm{cnx}}$)

Given a $256\times 256$ grayscale input $[Y, Y, Y]$, a frozen ImageNet-pretrained ConvNeXt-Tiny truncated at Stage 3 ($12.35\text{M}$, stride 16) extracts $384\times 16\times 16$ spatial tokens, which are projected onto a training-fit $32$-D PCA basis $W_{32}^{\mathrm{cnx}} \in \mathbb{R}^{384\times 32}$ and spatially centered:
$$Z = (W_{32}^{\mathrm{cnx}})^\top P_{\mathrm{cnx}}\!\left(I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top\right) \in \mathbb{R}^{32\times 256}, \quad N = 256.$$

**Proposition (Stiefel Polar Projection & Second-Order Neutralization).** Assuming full row rank $\mathrm{rank}(Z) = 32$ with compact SVD $Z = U\Sigma V^\top$ ($U \in O(32), \Sigma \succ 0, V^\top V = I_{32}$), the polar quotient
$$Q_{32}^{\mathrm{cnx}}(x) = \sqrt{N}\, U V^\top \in \mathbb{R}^{32\times 16\times 16}$$
is the unique Frobenius-nearest tensor to $Z$ satisfying exact zero spatial mean ($Q_{32}^{\mathrm{cnx}}\mathbf{1} = \mathbf{0}$) and exact identity sample Gram covariance ($\frac{1}{N} Q_{32}^{\mathrm{cnx}}(Q_{32}^{\mathrm{cnx}})^\top = I_{32}$).

*Why this matters theoretically:* Diagonal whitening only normalizes channel variances (the diagonal of $Z Z^\top / N$), leaving all $\binom{32}{2} = 496$ off-diagonal covariances intact—which a linear probe exploits to classify source style at **$95.67\%$** accuracy. By projecting onto the Stiefel manifold $\mathcal{V}_{32}(\mathbb{R}^{256})$, every pairwise channel correlation is driven to zero, collapsing 5-way Gram probing from **$91.33\%$** to **$20.67\%$** ($20\%$ uniform random floor), while preserving $76.33\%$ spatial layout predictability.

**Style Pre-Baking via Sub-School Bank ($K=8$, 417-D):** Instead of relying on expensive online cross-attention to arbitrary reference images at inference time (like diffusion baselines running at $5\text{--}30.4\,\text{s/img}$), CLEAVE *bakes* target movement priors offline. Each style is represented by $K=8$ spherical $k$-means sub-school centroids $u_{y_t,k}^{\mathrm{cnx}} \in \mathbb{R}^{417}$ (27-D Oklab statistics + 6-D Haar energy ratios + 384-D RGB ConvNeXt-S3 mean), paired with $4\times 4$ grayscale scene keys for zero-reference cosine routing at test time.

---

### 2.2 Filter II: Dual-Core E $\to$ A3 $\to$ P Transport

#### Theoretical Motivation: Why a Single Network Fails Both Regimes
In a self-paired flow matching model trained on real paintings, the Bayes-optimal conditional expectation at $(z_{\tau_0}, \tau_0, y_t)$ under residual source-neighborhood ambiguity $\tilde{\mathbb{P}}_{y_t} = (1-\eta)\mathbb{P}_{y_t} + \eta\mathbb{P}_{\mathrm{amb}}$ concentrates within $\mathcal{O}(1-\tau_0)$ of $z_s$ whenever the cross-movement margin satisfies:
$$\frac{\tau_0^2\,\mathrm{dist}(z_s, \mathrm{supp}(\mathbb{P}_{y_t}))^2}{2(1-\tau_0)^2} \gg \log\frac{1-\eta}{\eta\pi_{y_s}}.$$
Empirically, scaling a single self-paired flow $260\times$ ($0.13\text{M}\to 34.2\text{M}$) boosts $\tau_0=0$ unconditional synthesis ($20.0\%\to 49.3\%$) yet *degrades* $\tau_0=0.7$ editing ($10.67\%\to 6.67\%$). Moreover, forcing a single shared $58.04\text{M}$ U-Net (`Unified58M`) to handle both subtle high-content edits and radical painterly redraws trails the specialized E+P system by $-20.84\,\text{pp}$ at $C=0.50$ and $-16.50\,\text{pp}$ at $s=1.50$.

#### Asymmetric Specialization
1. **E-Core (`UnifiedHybridUNet`, $11.13\text{M}$, 1-NFE)**:
   - Operates at full $64\to 32\to 16\to 32\to 64$ latent resolution with gated source high-frequency inputs $(1-0.80\lambda) P_Y(z_s)$ and $(1-0.80\lambda) C_{64}$, plus bottleneck $Q_{32}$ SPADE and spatial AdaGN routing.
   - Outer residual parameterization:
     $$z_{\mathrm{E}}(\lambda) = z_0^\perp(z_s, y_t; \lambda) + \lambda\,\Delta_{\theta_{\mathrm{E}}}(z_s, \gamma_{\mathrm{skip}}(\lambda)C_{64}, Q_{32}^{\mathrm{cnx}}, y_t),$$
     guaranteeing exact mathematical identity at $\lambda=0$.
   - For high-content requests ($\lambda \le 0.75$), **E-Core exits directly through S10B without ever invoking P-Core**.

2. **Analytic A3 Calibration ($0$ Params)**:
   - When painterly redrawing is requested, $z_{\mathrm{E}}$ is orthogonally decomposed along the latent luminance axis $\hat{w}_Y$ ($P_Y = \hat{w}_Y\hat{w}_Y^\top$, $P_C = I_4 - P_Y$).
   - Low-frequency luminance $L_{\mathrm{low}}$ ($19\times 19$ separable Gaussian, $\sigma=4.5$) and chroma $P_C z_{\mathrm{E}}$ are affinely aligned to the target movement's core moments ($\alpha_y=\alpha_c=1.0$) while keeping $L_{\mathrm{high}}$ untouched, then noised to $z_{\tau_0} = (1-\tau_0)\epsilon + \tau_0 z_{\mathrm{A3}}$.
   - **Mechanism**: E-Core + A3 shifts the starting point from the source basin into the target manifold, lifting fixed 44M P-Core Top-1 accuracy at $s=1.00$ from $10.17\%$ (raw source) / $17.17\%$ (chroma-matched source) to **$69.00\%$** ($+49.00\,\text{pp}$ over chroma-matched start).

3. **P-Core (`PCoreSLFUNet`, $44.54\text{M}$, 6 Nominal Steps)**:
   - **Drops all $64\times 64$ and $32\times 32$ source skip connections**. Structural conditioning $(Y_{16}, \gamma Q_{32}^{\mathrm{cnx}})$ enters *exclusively* at the $16\times 16$ bottleneck via SPADE, forcing $32^2$ and $64^2$ decoder stages to synthesize genuine painterly strokes rather than copying source edges.
   - Trained cleanly via **Noise-to-Data Flow Matching** with Pseudo-Huber velocity loss ($\delta=0.05$) and weak $Y_{16}$ consistency—importantly, **recent R5/R6/R6.1 and Shan-shui ablations show that expensive pixel-space S10/Patch-SWD critics are unnecessary during P-Core training** (`disable_s10_swd=True` cuts training time by $\sim 30\%$ and VRAM by $\sim 36\%$ with matched/better Pareto quality).
   - Inference uses 4-branch decoupled CFG ($v_{00}, v_{0c}, v_{s0}, v_{sc}$) integrated via DPM-2M (midpoint first step $\Rightarrow 7\times 4 = 28$ conditional P evals $+ 1$ E eval $= 29$ total flow evals).

---

### 2.3 Filter III: Compact Pruned Decoding (`S10B`, $10.66\text{M}$)

Full SD-VAE decoders ($49.49\text{M}$) act as natural-image restoration priors. Applying structured Taylor channel pruning ($78.5\%$ channel removal, widths $[64, 128, 192, 256]$) followed by L1 + LPIPS perceptual recovery produces **S10B** ($10.66\text{M}$). On identical frozen P8 latents, S10B boosts CSD Top-1 by **$+7.33\text{ to }+12.17\,\text{pp}$** over full SD-VAE (and outperforms $49.5\text{M}$ WikiArt-FT, which over-smooths high frequencies) while decoding **$3.43\times$ faster**.

---

## 3. Design Thinking: What Actually Worked vs. What Was Pruned

Across V8–V37 and R4–R6.1, our iterative scientific audits clarified a crisp boundary between genuinely effective mechanisms and complexity that can be safely discarded:

| Component / Idea | Verdict | Empirical Evidence & Architectural Lesson |
|---|---|---|
| **Stiefel $Q_{32}$ Polar Quotient** | **Keep (Core)** | Neutralizes 2nd-order Gram leakage ($91.3\%\to 20.7\%$), outperforms diagonal whitening on dual seeds ($+4.8/+6.7\,\text{pp}$ at $s=1.00$). |
| **Dual-Core E $\to$ A3 $\to$ P** | **Keep (Core)** | E+A3 breaks source-lock ($+49\,\text{pp}$); 1-NFE E handles high-content cleanly; $44.54\text{M}$ P beats $58\text{M}$ unified network by $+20.8\,\text{pp}$ at $C=0.50$. |
| **S10B Pruned Decoder** | **Keep (Core)** | $78.5\%$ smaller, $3.43\times$ faster decode, $+7.3\text{ to }+12.2\,\text{pp}$ Top-1 on identical latents. |
| **P-Core Pixel-Space SWD** | **Drop / Optional** | R6/SWD ablations show `SWD-off` saves $\sim 30\%$ training time & $\sim 36\%$ VRAM while staying statistically tied across `s060–s125` and improving `DINO-C` (`+.0136`) at `s150`. |
| **Dense $32^2$ Adapters (`Q64+` / `SemanticControl`)** | **Drop** | V33/V34 showed $32\times 32$ structural injection pulls down matched-content style frontier (`-0.0137` to `-0.0159` DINO-S). Coarse $16\times 16$ bottleneck is optimal. |
| **Continuous 417-D / 1101-D Mixing** | **Drop** | Convex blending averages out distinctive sub-school brushstrokes (`-0.0128` DINO-S at matched $C$). Discrete $K=8$ routing wins. |
| **Encoder Pruning (`enc20`) & 1-Branch CFG Distillation** | **Drop** | `enc20` degrades high-content `DINO-C` (`-0.0064` to `-0.0092`); 1-branch CFG drops `s150` Top-1 by `-7.83\,\text{pp}$. Keep intact `A0` (use lossless FP16 TRT instead). |
| **Self-Paired Scaling / Longer Restart Training** | **Drop** | Scaling self-paired flows worsens source-lock; blindly extending P past 3,500 steps (without optimizer continuity) or switching to Muon without fixing supervision yields no Pareto win. |

---

## 4. Generalization Proof: Zero-Training-Overlap Transfer to Chinese Shan-shui

To prove that CLEAVE's architecture is not overfit to WikiArt's 5 Western-centric movements, we ported the exact **SWD-off CLEAVE pipeline** (`src/shanshui/` & `src/shanshui_styles/`) from scratch to real landscape photographs $\to$ **Three Traditional Chinese Shan-shui Sub-Styles**: **Ink Wash (水墨)**, **Light Crimson (浅绛)**, and **Blue-Green (青绿)**.

1. **Zero-DINO & Zero-Leakage Data Curation (`data_p0.py`)**:
   - Deduplicated paintings via MD5 and perceptual dhash (Hamming $\le 4$ grouping so near-duplicates never span train/val/test).
   - Classified authentic landscapes via Qwen3-VL-8B; neutralized antique yellowed paper on `ink_wash` scans via vermilion-seal-protected adaptive desaturation (`neutralize_yellowed_ink`).
   - Enforced strict `from_scratch=True` initialization and strictly forbade cross-painting conversion (only `Photo → 3 Substyles` during teacher synthesis).
2. **Quantitative Proof (`runs/shanshui_v35` & `runs/shanshui_p0_3styles_v3`)**:
   - Applying the frozen Western `C2` model directly to 200 landscape photos collapses content (`DINO-C = 0.2896`). Training CLEAVE from scratch on Shan-shui restores structural fidelity (`Shanshui_EP_s065`: `DINO-C = 0.6661, DINO-S = 0.6111`; `Shanshui_P_only_s085`: `DINO-C = 0.4412, DINO-S = 0.6957`).
   - On the 450-task 3-substyle benchmark (`150 test photos × 3 substyles`), V3 clean curation boosts 3-way CSD Top-1 accuracy from **$71.33\% \to 85.11\%$** (`EP s=0.85`) and **$76.22\% \to 90.22\%$** (`EP s=1.00`, with Ink Wash `100%`, Blue-Green `98.0%`, Light Crimson `72.7%`).
3. **Interactive Deployment (`ShanshuiEngine` + Web Studio)**:
   - Runs at $512\times 512$ on consumer GPUs ($<1\,\text{GB}$ VRAM) or multi-threaded FP32 CPU without requiring test-time reference images—demonstrating the practical advantage of **pre-baked sub-school priors**.

---

## 5. Open Boundaries & Next Engineering/Research Directions

1. **Continuous E $\leftrightarrow$ P Transition**: Currently `E+A3` ($\lambda=0.60$) and `P` ($s=0.60$) exhibit a discrete latent jump ($\text{RMSE}=0.1935$). Unifying the transition interface (or distilling an intermediate $2$-step bridge specifically around $s\in[0.55, 0.70]$) remains open.
2. **Hard Movement Brushstroke Geometry vs. StyleGallery**: On closed-set `Cross600`, CLEAVE leads StyleGallery by $+10.02\,\text{pp}$ CSD Top-1 at $C=0.611$, but still trails by $-0.0210$ in DINO-S; Early Renaissance and Ukiyo-e require stronger $s\ge 1.25$ distortion.
3. **Open-Reference (`CLEAVE-One`) Supervision**: `V37` revealed that Task A (`proxy latent + target Q32`) created an $81.14\%$ gradient shortcut. Future open-reference work must extract `Q32` strictly from the proxy input itself and design non-collapsing brushstroke losses without class labels.
4. **Fine-Grained Light Crimson vs. Ink Wash Separation**: In the Shan-shui 3-substyle task, $38/150$ `light_crimson` outputs at `s=1.00` still drift toward `ink_wash` in CSD space because subtle ochre/umber pigment washes share low-saturation statistics with ink wash. Enhancing chroma-aware sub-school separation in A3/417-D conditioning is the highest-leverage next step for Shan-shui.
