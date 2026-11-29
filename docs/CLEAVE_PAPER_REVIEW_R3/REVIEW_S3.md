# REVIEW_S3 | 3060 execution status and recovered P9B result

Updated 2026-11-29. The canonical test750 is a development set, not an independent holdout.

## Recovered existing result: decoder direction endpoints

The 4090 archive contained all 18 P9B arms with 750 scored rows per arm and raw metadata. I restored them locally, verified each recovered file against its source SHA-256, and recomputed same-requested-target finite endpoint contrasts from exact paired Cross600 task rows. Bootstrap resamples 150 source clusters 2,000 times (seed 20261129).

| Endpoint contrast, s=1.00 | D2 S10B minus D0 SD-VAE | 95% source-cluster CI | Interpretation |
|---|---:|---:|---|
| Target-class CSD score, correct endpoint minus wrong endpoint | -0.0148 | [-0.0175, -0.0118] | D2 is lower on this registered directional score; no claim of improved target direction over D0 |
| Target DINO-S score, correct endpoint minus wrong endpoint | +0.0033 | [+0.0010, +0.0058] | Small positive contrast on this score only |

These are finite endpoint differences, not local derivatives. Actual wrong-target-follow and correct-target Top-1 remain separate measures. Full per-decoder, s=.85/.1.00 contrasts and all input hashes are in `runs/paper_evidence_r3/s3/p9b_directional_existing.json`; source file inventory is `runs/paper_evidence_r3/asset_recovery_4090.json`.

## Live 3060 queue

- The 650-image NS10 audit (150 test sources plus 500 WikiArt) completed in 38.1 seconds. Its output is `runs/paper_audit/f7_3060/stiefel_ns10_audit.json`.
- Existing hot assets were restored to I: the deploy bundle, A0/S10/E/P batch-1 and batch-4 TensorRT engines, C2 checkpoint, required small caches, and C0 22M checkpoint. The 1.10 GB Stiefel cache was copied from the local repository to I. The old F copies remain as cold archive. SHA-256 for Stiefel cache is `6ff639b1a8f584fc58c765b4470ebbfa2c30a910eee4e93d502246c7cfb652da`; C0 checkpoint SHA-256 is `cfe8589de67b5f72fd17713f15d2277b9d09e301d6529acc8c5f46d3c3afcdd4`.
- `cleave-r3-continue` is active under tmux. At the latest check, E .75 optimized-control generation had begun; GPU was 99% utilized at 3.2 GiB. The queue then runs the A0-only TRT E/P gates and B3 capacity-by-startpoint four-cell evaluation. Per-stage state and logs are under `runs/paper_evidence_r3/continuation/`.
- B3 uses the registered P8 schedule and current 22M/44M checkpoints. Old V34 s=.85 results have a different conditioning contract and are not substituted.

No checkpoint was deleted. Pareto figures have not been changed because these are decoder contrasts and execution diagnostics, not a completed new eligible model point. Deployment quality and B3 conclusions remain pending until their full 750-row stages finish.