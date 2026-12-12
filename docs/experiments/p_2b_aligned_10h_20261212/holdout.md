# P-Core aligned experiment: Holdout-750

## What this set measures

The runnable holdout contract is the frozen V18 latent cache at `runs/v18/cache/ccf_pool_cache.pt` plus `runs/v34_frontier/holdout/holdout_750_spec.pt` and `runs/v32_nodino/cache/cnx_stiefel_cache.pt`. It selects 150 source works from a 300-work pool, pairs each source with all five target movements, and reports 600 cross-style plus 150 same-style tasks. Generation uses the fixed cached source latents, structure maps, and Q32 maps; the new P-Core weights do not require retraining or image re-encoding.

This is a **work-disjoint Holdout-750**, not Artist-Holdout-750. The selected 150 works have no exact work overlap with the 4,400 training works or `tasks_750` / `references_v1`, but artists recur across those pools. A CPU identity audit found 94 distinct selected source artists; 90 also occur in the 4,400-work P-Core training set, 45 occur in `tasks_750`, and 17 occur in `references_v1`. The 150 holdout source and 150 holdout reference works are item-disjoint, with 44 artists shared between them. Therefore, label results as work-disjoint Holdout-750 and make no artist-OOD claim.

The separate rebuilt F1 Artist-Holdout contract has no binary spec tensor in this checkout, but its frozen source contract is available as `runs/paper_evidence_r3/f1/rebuilt_v1/f1_reference_contract.jsonl`, with `f1_reference_contract.provenance.json` and `artist_holdout_audit.json`. CPU verification found 750 contract rows, 150 works, 38 distinct source artists, all 750 tasks cross-style, and zero source artist overlap against `tasks_750` or `references_v1`; the audit also records zero overlap against train4400 and V36 seen artists. Its contract SHA and ordered source selection are distinct from the V18 cache. It could support a future separate artist-holdout build only after reconstructing and validating the tensor spec and images; it is not the V18 Holdout-750 and cannot be replaced by it or combined with it.

## Existing images and repaired scoring

`runs/holdout_20261212/measured/` contains six scored arms. All six have the same 750 task IDs, source identities, source-style labels, and target ordering. Four P00 imagesets have retained 750 PNGs each and legacy `meta.json`: `ho_P00_k1_2b_s085`, `ho_P00_k1_2b_s090`, `ho_P00_k1_4b_s090`, and `ho_P00_k8_4b_s090`. The `ho_A_k8_4b_s085` and `ho_P10_k1_2b_s085` rows have no retained raw image sets. The surviving P00 PNGs can be rescored without generation; the two other arms cannot be fully rescored from this checkout. Their legacy inference used E-Core λ=.75, an earlier K1+2B schedule with `lscale=.878`, and a different draw order (`EVAL_SEED + 777` batched per task, rather than the canonical source-indexed epsilon used by the new sweep). Rescored legacy images are useful as corrected referee checks only, not as matched candidate arms under the final Holdout config.

The historical evaluator passed the `uint8` source reference directly to `FeatureStack.lpips_vs`, whose reference input contract is RGB `[0,1]`. This raises legacy LPIPS by using a 0–255 reference tensor. The new evaluator explicitly converts source RGB with `float().div(255.0)` and writes a fresh `eval.json` under its own output root. The old evaluation files remain untouched. New scores are the corrected LPIPS protocol; historical DINO, CLIP, CSD and target rows can serve as identity/protocol evidence, but their legacy LPIPS values must not be compared or reported.

Generation reuses the frozen V18 source latent, content structure and Q32, but recomputes the E-Core draft with the selected `lambda_E` and deterministic source-indexed noise. The draft is then transformed with A3 and passed into the P-Core. The E-Core weights, A3 priors, K8 bank, S10 decoder and P-Core checkpoint are hash-pinned. The raw output manifest records that the source-image encoder is skipped because the frozen cache already contains its result.

`RawWriterV35` writes V35 raw batches and requires a CUDA decoder. The new path writes lossless S10 PNGs and a `PNGWriter` manifest directly, bypassing that writer. It accepts both the old root-level task-ID PNG layout and the current `images/` PNGWriter layout for rescoring. Before using old raw results, it verifies all 750 files and the frozen task order.

## Candidate contract and commands

The runtime config skeleton is `runs/p_2b_aligned_10h_20261212/holdout_config.json`; it is deliberately marked `schedule_pending_sweep_lock_and_P11_checkpoint`, so generation refuses it until the final schedule and P11 checkpoint identity are locked. Freeze `lambda_E`, the selected sweep `tau0`, `ws`, `wc`, `wsp`, `rescale_phi`, `gamma`, `guidance_scale`, `late_scale`, `lscale=0`, six solver steps, midpoint startup, `alpha_y`, and `alpha_c`. Each arm entry binds a P-Core EMA checkpoint path to its SHA-256. The P00 anchor is required to match the registered checkpoint SHA-256 `cb7dbaaef610309452ec48a95b50a1153405920880eb61408abb33243effbd16`. Configuration `asset_sha256` must also freeze the Holdout spec, V18 cache, Stiefel cache, E00, S10B, K8 bank and A3 priors. The files in `bundle_P00` are checked against configured hashes. Keep the selected sweep summary and this materialized Holdout config under the experiment run directory; runtime checkpoints and PNGs are not source-controlled.

Run the CPU-only checks without initializing CUDA:

```powershell
python -m exp.p_2b_aligned_10h_20261212.holdout --smoke --config runs/p_2b_aligned_10h_20261212/holdout_config.json
```

`--smoke` is contract/IO-only. It intentionally runs while the schedule config is pending and never initializes CUDA.

Once the sweep has written the final immutable Holdout config and the P11/P12/P13 checkpoints have passed hash checks, generate paired arms with one shared protocol and noise realization:

```powershell
python -m exp.p_2b_aligned_10h_20261212.holdout --config runs/p_2b_aligned_10h_20261212/holdout_config.json --generate --arms P00 P11 P12 P13
```

Score corrected RGB01 LPIPS and the frozen DINO/CLIP/CSD referees after generation. Scoring takes arm names already listed in the config:

```powershell
python -m exp.p_2b_aligned_10h_20261212.holdout --config runs/p_2b_aligned_10h_20261212/holdout_config.json --score --score-raw runs/p_2b_aligned_10h_20261212/raw/P00 runs/p_2b_aligned_10h_20261212/raw/P11 runs/p_2b_aligned_10h_20261212/raw/P12 runs/p_2b_aligned_10h_20261212/raw/P13 --device cuda
```

To recompute all referee rows for a retained old P00 arm without regenerating it, point scoring directly to its existing raw PNG directory and write the result under the new experiment's measured path:

```powershell
python -m exp.p_2b_aligned_10h_20261212.holdout --config runs/p_2b_aligned_10h_20261212/holdout_config.json --score --score-raw runs/holdout_20261212/raw/ho_P00_k1_2b_s090 --device cuda
```

This rescoring uses the current 150-reference DINO feature bank and `ref_clip` prototypes embedded in `holdout_750_spec.pt`, the frozen spec's source `src_dino` and `src_csd`, the CSD prototype cache loaded by FeatureStack, and fresh FeatureStack DINO/CLIP/CSD/LPIPS models. These are consistent with the historical `src.eval.holdout` protocol, but they are a different source of reference and referee artifacts than the generic Test750 scoring cache. Do not pair this repaired arm with outputs scored by a different reference contract without re-scoring them together.

No GPU generation or scoring is part of the CPU smoke check. The smoke validates the 750-task frozen identity, all 6 legacy measured task mappings, the 4 complete retained P00 PNG sets, PNGWriter round-trip, and the `255 -> 1.0` LPIPS reference conversion. The parent plan assigned 70 minutes to Holdout and control validation. Reserve that full stage, measure each arm's generation and referee time, then use actual measurements to determine whether four arms fit. The generator writes 16 tasks per batch and referee microbatch defaults to 16.

## Provenance boundaries

All arms must keep the same frozen task order, source cache, `EVAL_SEED + 777` source-indexed noise, E-Core lambda, analytic startpoint coefficients, K1 bank, S10 decoder, and canonical `integrate_k1_nostruct` implementation. The per-task trace stored in each raw manifest records effective style guidance for every velocity evaluation. Results are paired across the same 150 source clusters and reported separately as Cross600, Same150, and All750. A CPU source-cluster bootstrap can follow after corrected eval files exist. Holdout must not influence further schedule selection; the sweep subset already serves calibration.

The current probe selector is 7 sources per source movement with all five targets, or 175 tasks with 140 cross and 35 same. It is a stratified Test750 calibration subset only, not an artist-OOD subset. Freeze the schedule before this full Holdout-750 pass. The full Holdout-750 E-Core/P-Core output and referee require GPU time; do not equate the CPU smoke with a full-chain run. The plan reserves 70 minutes for four generation arms and referee scoring. The actual stage duration and per-arm peak VRAM must be written into the run record when it is executed.
