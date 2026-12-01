# P-Core SWD Ablation

2026-12-01. This is one 3500-update P-Core scratch run with the high-t S10/VGG/ConvNeXt image-space SWD critic disabled. It does not remove E-Core's image-space losses or change the production checkpoint. The No-SWD run was evaluated on the frozen P8 Final S10 schedule and compared with the existing P8 Final C2 checkpoint.

## Matched evaluation

All points are from the full 750-task protocol; the plots show the Cross600 subset. For `s060`, `s085`, `s100`, `s125`, and `s150`, No-SWD and P8 Final raw metadata agree on decoder, E-Core A3 startpoint, Q32, schedule, six nominal integration steps, and task count. The `s085_wrong` condition is a separate control and is excluded from quality frontiers. P8 Final is the formal SWD-on reference. The older Stage-C C2 `s085` score is not used as the ablation baseline because it used a different startpoint and inference schedule.

| Strength | SWD | DINO-C | DINO-S | CSD Top-1 | LPIPS | Same150 Top-1 |
|---|---|---:|---:|---:|---:|---:|
| s060 | on | .7813 | .4636 | 38.83% | .4700 | 98.67% |
| s060 | off | .7818 | .4653 | 39.00% | .4691 | 98.67% |
| s085 | on | .6514 | .5261 | 57.83% | .5473 | 96.00% |
| s085 | off | .6530 | .5265 | 58.50% | .5458 | 97.33% |
| s100 | on | .5502 | .5597 | 69.67% | .5960 | 94.67% |
| s100 | off | .5560 | .5580 | 71.50% | .5922 | 94.67% |
| s125 | on | .4678 | .5749 | 80.83% | .6442 | 96.00% |
| s125 | off | .4766 | .5743 | 81.00% | .6411 | 96.00% |
| s150 | on | .3435 | .5919 | 91.17% | .7233 | 97.33% |
| s150 | off | .3570 | .5881 | 89.67% | .7106 | 96.00% |

Wrong-target control at s085: SWD-off target Top-1 is 1.67% (wrong-target accuracy is also low on the SWD-on P8 reference). The control is saved with the run, not included as a Pareto point.

## Paired task uncertainty

The paired bootstrap resamples 150 source images and keeps their four cross-style target tasks together. It measures task-sample uncertainty for these fixed checkpoints; it does not measure training-seed uncertainty.

| Strength | Δ DINO-C | Δ DINO-S | Δ Top-1 (pp) | Δ LPIPS |
|---|---:|---:|---:|---:|
| s060 | +.0005 [−.0006, +.0016] | +.0017 [+.0006, +.0029] | +.17 [−.83, +1.33] | −.0008 [−.0013, −.0004] |
| s085 | +.0015 [−.0013, +.0043] | +.0003 [−.0021, +.0027] | +.67 [−1.17, +2.50] | −.0015 [−.0025, −.0005] |
| s100 | +.0058 [+.0016, +.0101] | −.0017 [−.0054, +.0019] | +1.83 [−.50, +4.17] | −.0038 [−.0054, −.0023] |
| s125 | +.0087 [+.0037, +.0137] | −.0006 [−.0049, +.0036] | +.17 [−1.83, +2.17] | −.0031 [−.0046, −.0015] |
| s150 | +.0136 [+.0082, +.0188] | −.0038 [−.0098, +.0022] | −1.50 [−3.50, +.50] | −.0127 [−.0154, −.0100] |

Values are No-SWD minus SWD-on. DINO-C, DINO-S and Top-1 are higher-is-better; LPIPS is lower-is-better. Top-1's source-cluster bootstrap interval includes zero at all five strengths; its mean is also the difference of the paired accuracy means. The non-thresholded DINO and LPIPS intervals describe per-source evaluator variation, not between-seed variation. Matched-content interpolation and full bootstrap arrays are in [`analysis.json`](analysis.json), and source evaluation hashes and metadata are in [`results.json`](results.json).

The evidence shows little loss over the tested curve: low and middle strengths are statistically close, while s150 trades 1.5 pp Top-1 for better content preservation and lower LPIPS. This is a single No-SWD seed against a historical SWD-on checkpoint. It supports making P SWD-off the next default candidate, but does not establish seed-level non-inferiority or remove the need for an independent confirmation run.

## E-Core and costs

The green curve in the combined plot is the original trained E-Core under its own one-NFE intensity sweep. It is a system-level reference, not an E-Core SWD-off experiment. E's RGB/perceptual loss path was untouched by this P-Core ablation.

No-SWD took 29.56 minutes for 3500 updates at microbatch 64×2 and allocated 12.046 GiB peak. Historical SWD-on C2 took 44.34 minutes at microbatch 32×4 and 7.248 GiB; its memory number is not comparable to No-SWD. A closer historical batch-shape reference, P4 R0 at 64×2, took 41.52 minutes and allocated 18.951 GiB, but used another seed and trainer revision. These observations suggest about 29–33% shorter training and about 36% lower allocated peak versus the P4 historical reference; they do not isolate SWD as the only cause. SWD is a training-only critic and its removal does not make normal inference faster.

## Figures

- [`P-Core SWD and E-Core combined Pareto`](figures/swd_pareto.svg)
- [`E-Core reference Pareto`](figures/ecore_pareto.svg)
- [`Interactive comparison`](figures/swd_pareto.html)

To refresh after a new verified run, first export its completed test750 measurements with `python docs/performance/swd_ablation/export.py <repo-root> <output.json>`, then run `python docs/performance/swd_ablation/plot.py` from the repository root. The command `python docs/performance/plot_cleave_pareto.py --swd-ablation` refreshes this focused view and the canonical latest Pareto figure after confirming the underlying P8 reference artifacts are current.
