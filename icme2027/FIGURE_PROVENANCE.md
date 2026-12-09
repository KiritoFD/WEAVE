# Figure provenance and scope

## WikiArt visual comparison

The main figure uses paired tasks `0461` (Rococo to Impressionism) and `0034` (Early Renaissance to Ukiyo-e) from `fig_final_picks_v2/`. Every column in a row uses the same source and target movement. The Target Ref column uses the fixed style exemplar from `docs/baseline/StyleGallery/sg750_manifest.csv` at the same task index. The Qwen-Image-2.1-Turbo column uses the corresponding All750 output from `docs/baseline/QwenImage21Turbo/images/`. The CLEAVE columns use E at $\lambda=.75$ and E-to-P at $s=1.00$. The rendering code is `scripts/make_qualitative_figure.py`; it does not register or retouch image content.

Seedream 4.5, StyleShot, StyleGallery, and StyleID consume a test-time style reference; CLEAVE consumes the target movement label and its offline style bank. The times in the figure headings are the warm settings in Table I, not timings measured for these three individual images. The visual rows are examples, while All750 scores in Table I are aggregate results.

## Main-table protocol and gaps

Table I, Fig. 1, and the WikiArt mechanism results use All750. The Qwen row uses `docs/baseline/QwenImage21Turbo/eval/eval.json`. StyleShot has 745 valid outputs and Seedream 4.5 has 720. At StyleGallery's All750 content score `0.6304`, CLEAVE reaches `70.55%` Top-1; the paper's Fig. 1 and abstract display the matching `+9.35` pp lead. The All750 identity scores are in `runs/v6/evaluator_v2_all_results.json`.

Table I's CSD Top-1, DINO-S/C and the Fig. 1 points are All750 aggregates. CLIP-S and LPIPS for the V6 baselines come from `runs/v6/evaluator_v2_all_results.json`; StyleGallery, Hist2Style, and Qwen use their own full-task `eval.json`. The three E points use full 4090 `eval.json` files under `runs/v35_final/measured/`: `P9_E_A0_l050` (SHA-256 `b38f954a8a5bce1fa067d2e0c25fae11f8e108dee1f223f1722c567fe63b1450`), `P9_E_A0_l075` (`b9ff104b60316e5ee754f968527772b74b65574e2f59e151a253665f3ea41ada`), and `P9_E_A0_l090` (`b0bf69718c17f28987364b306dae8bd2ca045f4b4ca7203f2517dca208088511`). E-to-P $s=1.50$ uses `P8_CLEAVE_Final_s150` (`9492ac00e8b09c0ce11178c6601382e0cf2d6705960b8cd0c9c80a589b65c8b6`); $s=1.00$ uses the local measured `eval.json`.

The table uses `--` for data that is not verified under its stated definition:

| Entry | Missing field | Reason / source needed |
|---|---|---|
| AdaIN | Inference time | No warm latency in `comparison.json`. |
| Target exemplar | All750 DINO-C, CLIP-S, LPIPS | Existing `.2190/.2200` DINO-C constants lack a traceable All750 per-task evaluation. The fixed vertical bound was removed from Fig. 1. |

CLEAVE-One reaches `55.54%` All750 Top-1 at matched DINO-C `0.6304`.

The artist-holdout paragraph uses the independent rebuilt F1 results in `docs/archive/historical/reviews/CLEAVE_PAPER_REVIEW_R3/REVIEW_S1.md` and its `evidence/f1_final_report.json`: P at `s=1.00` is `72.13%` Top-1, with `11.33%` under wrong target labels. The older `72.40%` in `docs/system/OVERALL_REPORT.md` belongs to the historical holdout and is not the rebuilt F1 readout.

The parameter column uses reported model/backbone counts. AdaIN `144M`, CUT `7.0M`, and StyleShot `2.4B` come from the user's `F:/08_Documents/WEAVE.pdf` table; StyTr$^2$ `48M`, AesPA-Net `31M`, and StyleID `1.1B` from `docs/performance/MASTER_LEDGER.md`; Hist2Style `1.5M` from `docs/baseline/Hist2Style/README_REPRO.md`; Qwen `7B` from its [official model card](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo). StyleGallery `~1.2B` is an estimate for SD1.5 plus DINOv2-base and LoRA in the local inference script, not an exact weight count. Seedream is recorded as `API` in the user's table. CLEAVE E is `34.16+12.35+11.13+10.66=68.30M`, E-to-P is `68.30+44.54=112.84M`, and CLEAVE-One is `34.16+12.35+45.22+0.94+10.66=103.33M` from `docs/system/paper-audit/F0_PROTOCOL_AUDIT.md`. Latencies are the stored `ips` metadata in `comparison.json` converted to ms/image; CLEAVE is RTX 4090 B16. External timings use their original setups.

## Chinese Shan-shui visual comparison

The matched source, reference, and outputs are in `runs/shanshui_baselines/preset_selection10/`. `showcase.json` maps each task to one source photo, one style painting, and the four outputs. The main paper uses `huangshan6__ink_wash`, `changjiang6__light_crimson`, and `beiyue9__blue_green`. The figure is rendered by `scripts/make_shanshui_comparison.py`. Its photo tile includes a small inset of the shared reference supplied to StyTr2, AesPA-Net, and StyleGallery; CLEAVE receives the style label. All outputs in a row retain their original image content, without registration or selective crops.

These three rows come from a ten-image display set selected after inspecting CLEAVE outputs among 36 service presets, as documented in `docs/exp/SHANSHUI_BASELINE_COMPARISON.md`. They demonstrate visual behavior and do not establish a quantitative ranking. The current local records contain no matched full-set Shan-shui scores for the three external baselines and no verified training wall-clock for an amortized cost claim. The full ten-row comparison and per-file SHA-256 manifest are in `docs/presentation/figures/shanshui_comparison_1.png`, `docs/presentation/figures/shanshui_comparison_2.png`, and `docs/exp/data/shanshui_showcase10_manifest.json`.

## Subtractive audit

The current A3 source code defines A1 as low-frequency luminance matching and A2 as chroma matching. The paper uses this order; the four measurements become `72.67/71.47/74.00/72.53%` under All750. `docs/ablation/128plan.md` had the first two Cross600 labels reversed. A 4090 16-task True-2B latency sample reported `39.21` versus `18.58 ms/img`, but the corresponding full quality acceptance was not present at this revision. The paper makes no True-2B speed claim.

The audit figure in `supplementary.pdf` is recomputed in `scripts/make_subtractive_figure.py` from 75 complete 750-row evaluation files. Its left panel shows frozen-checkpoint A4 changes at matched All750 DINO-C anchors with 150 source-cluster bootstrap intervals; its right panel shows paired dual-seed E training changes relative to the full objective. Figure statistics, source paths, seed, and intervals are saved in `figures/fig4_subtractive_all750.json`. The 357-point original CSV is separately archived in `supplementary.zip` with its Cross600/Same150 columns intact. The paper's E gate and A3 equations were checked against `src/model/e_inputs.py`, `src/model/e_core.py`, and `src/train/core/support/analytic.py`: the gate scales input source luminance and C64, and A3 uses a Gaussian low-pass, not Haar.

## Revised main figures

`scripts/make_figures.py` plots the main All750 content–style and target-accuracy–throughput panels. The latter uses the same All750 CSD Top-1 points and reported speeds as Table I; filled markers denote pre-baked methods and hollow markers denote test-time-reference methods. `scripts/make_arch_overview.py` renders the three-filter conceptual diagram without deployment or audit numbers. `scripts/make_mechanism_summary.py` renders three aggregate All750 comparisons directly from Table II. Table II's same-latent decoder control is a separate re-decode of stored latents, which yields an S10B score distinct from Table I's generated-output export.

## Aligned mechanism visual (supplementary Fig. S2)

The visual uses task index 9, `Early_Renaissance/Early_Renaissance__andrea-mantegna_maria-with-the-sleeping-child-1455/Ukiyo_e`, in seven archived 750-task raw output batches under `runs/v35_final/raw/`. The exact arm names, source path, and Ukiyo-e target exemplar are in `figures/mechanism_task009/provenance.json`. `scripts/mechanism/extract.py` exports the stored `rgb_u8` arrays unchanged and verifies that the two decoder arms have bit-identical `z_final` latents. `scripts/mechanism/render.py` creates `fig_s2_mechanism_visual.pdf`; its only crops are identical 256-pixel face regions shown as separate 2x details beside both uncropped decoder outputs. The source preview is resized from its original painting to 512x512 with bicubic interpolation; the target exemplar is a 512x512 training painting. The unified-flow and specialized E+P images share this task and $s=1.00$ but are not claimed to be content-matched single-image endpoints. The figure illustrates a single task; numerical comparisons elsewhere are All750 aggregates.

The four fixed-latent Haar-HH ratios (full SD-VAE over S10B, 1.78–2.03×) are computed from `runs/v35_final/p9/decoder_texture_stats.json`; they describe rendered outputs, not a separate isolated pruning intervention.
