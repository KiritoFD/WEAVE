# Independent VLM-Based Perceptual Evaluation (`qwen3.8-flash`, 2026-12-13)

> **Scope & Checkpoint Note**: Because `4090` and `3060` were unreachable, this local evaluation compares **StyleGallery** against the local **`deploy_bundle_v35` (`s=0.90`)** HELIOS checkpoint (not the newer `P11 + I09` Round-4/5 checkpoint). `AesPA-Net` was stopped early at `96/150` content and `98/150` style requests per user instruction; **StyleGallery** and **HELIOS** completed all `150/150` tasks (`300/300` requests each).

## 1. Protocol & Objective Alignment (`n = 150`: 30 Sources × 5 Target Styles)

- **Evaluator**: `qwen3.8-flash` (`temperature=0`, `enable_thinking=False`), Blind Absolute Scoring (`1–10` integer scale), separate API calls for Content (`[source, output]`, no style label) and Style (`[3 held-out target references, output]`, no source image).
- **Task Split**: `Cross120` (120 cross-movement tasks) + `Same30` (30 same-movement tasks) = `All150`.
- **Objective Referee Check (`src.utils.FeatureStack`)**:
  - `Cross120`: HELIOS (`DINO-C=0.5755`, `DINO-S=0.5405`, `Top1=59.17%`) vs StyleGallery (`DINO-C=0.5792`, `DINO-S=0.5589`, `Top1=51.67%`).
  - `All150`: HELIOS (`DINO-C=0.6098`, `DINO-S=0.5613`, `Top1=65.33%`) vs StyleGallery (`DINO-C=0.5977`, `DINO-S=0.5804`, `Top1=59.33%`).

## 2. Paired VLM Results (10,000-Resample Source-Cluster Bootstrap)

| Split | Axis | StyleGallery Mean [95% CI] | HELIOS (`v35 s=0.90`) Mean [95% CI] | Paired Δ (`HELIOS − SG`) | HELIOS Win / Tie / Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cross120** | Content | 6.992 [6.433, 7.525] | **7.267** [6.667, 7.800] | +0.275 [-0.083, +0.642] | **41 / 37 / 42** (34.2% / 30.8% / 35.0%) |
| **Cross120** | Style | **2.367** [2.067, 2.667] | 2.275 [1.983, 2.575] | -0.092 [-0.375, +0.183] | **23 / 60 / 37** (19.2% / 50.0% / 30.8%) |
| **Same30** | Content | 7.100 [6.033, 8.100] | **8.267** [7.700, 8.733] | **+1.167** [+0.267, +2.133] | **13 / 9 / 8** (43.3% / 30.0% / 26.7%) |
| **Same30** | Style | **5.867** [4.833, 6.833] | 4.767 [3.733, 5.900] | -1.100 [-2.300, +0.133] | **8 / 9 / 13** (26.7% / 30.0% / 43.3%) |
| **All150** | Content | 7.013 [6.420, 7.580] | **7.467** [6.913, 7.953] | **+0.453** [+0.093, +0.833] | **54 / 46 / 50** (36.0% / 30.7% / 33.3%) |
| **All150** | Style | **3.067** [2.767, 3.353] | 2.773 [2.553, 2.993] | -0.293 [-0.613, +0.013] | **31 / 69 / 50** (20.7% / 46.0% / 33.3%) |

### Joint Dominance Counts (`HELIOS` vs `StyleGallery`)
- **All150 (`n=150`)**:
  - HELIOS strictly higher on Content: **54 / 150** (`36.0%`, ties `46`, losses `50`).
  - HELIOS strictly higher on Style: **31 / 150** (`20.7%`, ties `69`, losses `50`).
  - HELIOS Pareto-dominates SG (better on ≥1 axis without losing on the other): **38 / 150** (`25.3%`) vs SG Pareto-dominates HELIOS **48 / 150** (`32.0%`).
  - HELIOS better on both axes simultaneously: **6 / 150** (`4.0%`) vs SG **11 / 150** (`7.3%`).
  - HELIOS better on at least one axis: **79 / 150** (`52.7%`).
- **Cross120 (`n=120`)**:
  - HELIOS strictly higher on Content: **41 / 120** (`34.2%`, ties `37`, losses `42`).
  - HELIOS strictly higher on Style: **23 / 120** (`19.2%`, ties `60`, losses `37`).
  - HELIOS Pareto-dominates SG: **28 / 120** (`23.3%`) vs SG **38 / 120** (`31.7%`).
  - HELIOS better on both axes simultaneously: **2 / 120** (`1.7%`) vs SG **7 / 120** (`5.8%`).
  - HELIOS better on at least one axis: **62 / 120** (`51.7%`).

## 3. Per-Target-Style Means (`Cross120`, `n = 24` per style)

| Target Style | SG Content | HELIOS Content | SG Style | HELIOS Style |
| :--- | :---: | :---: | :---: | :---: |
| Early Renaissance | **8.00** | 7.62 | **1.67** | 1.50 |
| Impressionism | **8.12** | 6.83 | 4.54 | **5.67** |
| Minimalism | 4.08 | **6.38** | **2.08** | 1.71 |
| Rococo | **7.42** | 7.17 | **1.58** | 1.46 |
| Ukiyo-e | 7.33 | **8.33** | **1.96** | 1.04 |

## 4. Unified Dual-Axis Evaluation: `HELIOS_P11_s085` vs `StyleGallery` vs `Hist2Style` (450 Requests)

To evaluate the Round-4 `E00 × P11_newSched + I09 + 2B @ s=0.85` checkpoint downloaded from `4090` (`runs/deploy_bundle_p11_newSched/`) against **StyleGallery** and **Hist2Style** under a unified prompt returning both `content_score` and `style_score` in a single API call (`vlm_dual_scores_300.jsonl`, `450/450` completed, `qwen3.8-flash`, `temperature=0`, `enable_thinking=False`):

### Objective Referee Check (`src.utils.FeatureStack`, `n = 150`)
- **All150**: `P11_newSched_s085` (`DINO-C=0.5939`, `DINO-S=0.5720`, **`Top1=80.67%`**) vs `StyleGallery` (`DINO-C=0.5977`, `DINO-S=0.5804`, `Top1=59.33%`) vs `Hist2Style` (`DINO-C=0.8329`, `DINO-S=0.3921`, `Top1=29.33%`).
- **Cross120**: `P11_newSched_s085` (`DINO-C=0.5437`, `DINO-S=0.5570`, **`Top1=75.83%`**) vs `StyleGallery` (`DINO-C=0.5792`, `DINO-S=0.5589`, `Top1=51.67%`) vs `Hist2Style` (`DINO-C=0.8286`, `DINO-S=0.3476`, `Top1=12.50%`).
- **Same30**: `P11_newSched_s085` (`DINO-C=0.7944`, `DINO-S=0.6320`, **`Top1=100.00%`**) vs `StyleGallery` (`DINO-C=0.6719`, `DINO-S=0.6666`, `Top1=90.00%`) vs `Hist2Style` (`DINO-C=0.8499`, `DINO-S=0.5700`, `Top1=96.67%`).

### Paired Dual-Axis VLM Results (10,000-Resample Source-Cluster Bootstrap)

| Split | Axis | StyleGallery Mean [95% CI] | Hist2Style Mean [95% CI] | HELIOS (`P11 s=0.85`) Mean [95% CI] | `Δ (HELIOS − SG)` | `Δ (HELIOS − Hist2Style)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cross120** | Content | 7.067 [6.558, 7.567] | **9.625** [9.517, 9.717] | 6.517 [5.875, 7.100] | -0.550 [-0.983, -0.117] | -3.108 [-3.783, -2.500] |
| **Cross120** | Style | **4.450** [4.075, 4.808] | 2.575 [2.258, 2.917] | 4.117 [3.558, 4.717] | -0.333 [-0.833, +0.158] | **+1.542** [+0.958, +2.175] |
| **Same30** | Content | 6.900 [5.800, 7.900] | **9.967** [9.900, 10.000] | 8.367 [7.667, 8.933] | **+1.467** [+0.533, +2.467] | -1.600 [-2.333, -1.033] |
| **Same30** | Style | 6.233 [5.233, 7.200] | 6.367 [5.133, 7.533] | **6.667** [5.800, 7.467] | +0.433 [-0.400, +1.267] | +0.300 [-0.667, +1.333] |
| **All150** | Content | 7.033 [6.447, 7.580] | **9.693** [9.607, 9.773] | 6.887 [6.287, 7.420] | -0.147 [-0.587, +0.313] | -2.807 [-3.440, -2.253] |
| **All150** | Style | **4.807** [4.487, 5.127] | 3.333 [2.987, 3.680] | 4.627 [4.140, 5.160] | -0.180 [-0.653, +0.307] | **+1.293** [+0.820, +1.787] |

- **HELIOS vs Hist2Style Style Win/Tie/Loss**: `Cross120` = **68 / 38 / 14** (`56.7%` win vs `11.7%` loss); `All150` = **78 / 44 / 28** (`52.0%` win vs `18.7%` loss).
- **Metric Validity**: VLM cleanly separates `Hist2Style`'s near-identity behavior (`Content = 9.693`, `Cross120 Style = 2.575`) from active stylization (`HELIOS` `4.117`, `StyleGallery` `4.450`), confirming strong construct validity.

### Joint Dominance Counts (`HELIOS_P11_s085` vs `StyleGallery`)
- **All150 (`n=150`)**: Pareto-dominates SG on **39 / 150** (`26.0%`, vs SG `54 / 150`, `36.0%`); wins both axes on **17 / 150** (`11.3%`, vs SG `25 / 150`, `16.7%`); wins at least one axis on **75 / 150** (`50.0%`).
- **Cross120 (`n=120`)**: Pareto-dominates SG on **25 / 120** (`20.8%`, vs SG `48 / 120`, `40.0%`); wins both axes on **9 / 120** (`7.5%`, vs SG `20 / 120`, `16.7%`); wins at least one axis on **58 / 120** (`48.3%`).
- **Same30 (`n=30`)**: Pareto-dominates SG on **14 / 30** (`46.7%`, vs SG `6 / 30`, `20.0%`); wins both axes on **8 / 30** (`26.7%`, vs SG `5 / 30`, `16.7%`); wins at least one axis on **17 / 30** (`56.7%`).

### Per-Target-Style Means (`Cross120`, `n = 24` per style)

| Target Style | SG Content | Hist2Style Content | HELIOS P11 Content | SG Style | Hist2Style Style | HELIOS P11 Style |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Renaissance | 7.58 | **9.79** | 6.25 | **4.83** | 2.00 | 4.25 |
| Impressionism | 7.96 | **9.92** | 6.12 | **7.67** | 2.71 | **7.67** |
| Minimalism | 5.29 | **9.08** | 6.46 | 3.04 | **4.67** | 2.46 |
| Rococo | 7.33 | **9.83** | 6.46 | 3.33 | 1.71 | **3.71** |
| Ukiyo-e | 7.17 | **9.50** | 7.29 | **3.38** | 1.79 | 2.50 |

## 5. Artifacts
- Manifest: [vlm_manifest_150.json](file:///g:/WEAVE/runs/vlm_eval_20261213/vlm_manifest_150.json)
- Raw scores (initial isolated run): [vlm_scores_900.jsonl](file:///g:/WEAVE/runs/vlm_eval_20261213/vlm_scores_900.jsonl)
- Raw scores (`P11_s085` vs `StyleGallery` dual-axis run): [vlm_dual_scores_300.jsonl](file:///g:/WEAVE/runs/vlm_eval_20261213/vlm_dual_scores_300.jsonl)
- Downloaded `P11_newSched` bundle: [manifest.json](file:///g:/WEAVE/runs/deploy_bundle_p11_newSched/manifest.json)

