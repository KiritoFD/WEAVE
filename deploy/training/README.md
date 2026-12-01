# E-Core RGB objective ablation on the RTX 3060

This isolated study leaves accepted V35 weights and production inference untouched. It tests which RGB-decoded auxiliary objectives add value to E-Core training. “Pixel-space” here means objectives on S10-decoded images and perceptual or structural features, not pixel L1.

## Experimental arms

All five arms use the frozen source archive at `snapshots/cleave_e_pixel_ablation_v1.tar.gz`, the same V35 training recipe, training teacher, sample order and strength schedule, model and discriminator initialization, latent noise, optimizer, EMA and 2,800 updates. Patch-SWD and its extraction are off in every arm. LCN remains in every arm; in `latent_only`, it is computed on latent luminance without decoding.

| Arm | Active objectives | Removed against `rgb_no_swd` |
|---|---|---|
| `rgb_no_swd` | Moments, GSS, LCN and feature GAN | — |
| `no_gan` | Moments, GSS and LCN | Feature GAN (generator and discriminator updates) |
| `no_gss` | Moments, LCN and feature GAN | VGG grayscale self-similarity |
| `no_moments` | GSS, LCN and feature GAN | Oklab/VGG channel moments |
| `latent_only` | Latent Huber/Haar and latent LCN | RGB decoding, moments, GSS and GAN |

The four non-baseline contrasts are separate leave-one-out comparisons; their deltas must not be added to predict combined removal. Each output is evaluated on the full canonical Test750 with E-only lambda .75, the accepted S10 decoder and no Same150 bypass. Results report Cross600 and Same150 separately, plus 2,000 source-cluster bootstrap replicates. Test750 is a development set, not a blind holdout; intervals omit between-training-seed uncertainty.

## What the existing evidence establishes

There was no completed matched E-Core RGB/SWD ablation before this queue. The older `pair_v1` SWD-on run stopped at durable step 1,800 without a final checkpoint. The completed latent-only pilot scored Cross600 Top-1 29.00%, DINO-C/S .7538/.3732 and LPIPS .4990, but used a different initialization, so it does not isolate the RGB objectives.

Historical V28 Adv1NFE improved Cross600 Top-1 from 58.67% to 66.83% (95% CI +5.50 to +10.83 pp), with DINO-S .4792 to .5079 and LPIPS .6146 to .5833. That comparison jointly changed the relaxed latent loss, structure locks and Projected GAN, so it does not assign the gain to GAN or another single component. Existing P-Core SWD-off tests do not estimate E-Core RGB losses.

The matched five-arm queue is intended to resolve those gaps: the `no_gan`, `no_gss` and `no_moments` arms estimate each contribution with other listed objectives retained; `latent_only` gives a matched combined RGB-removal contrast against the newly trained baseline. Full training and task scoring are required before drawing conclusions.

## Run on the 3060

Repository root on WSL is `/mnt/i/Latent_Style/WEAVE`. The source archive is materialized once at `runs/deploy_3060/e_swd/pixel_ablation_source`; workers import only that copied source. Keep the queue in tmux, then start the five-arm queue serially:

```bash
export WEAVE_ROOT=/mnt/i/Latent_Style/WEAVE
python3 -u deploy/training/train/train.py --config deploy/training/config.json
```

The queue takes the shared `runs/paper_evidence_r3/f1/queue.lock`, then trains and evaluates one arm at a time. `status.json` identifies the current stage and arm. Each arm writes `progress.json`, a 200-update `resume.pt`, an all-update `final.pt`, an objective report, generated raw batches and measured Test750 metrics. The final report is `results.json`. Preserve all final checkpoints.

To resume a specific stopped arm, set `resume_arm` to that arm in the JSON config and launch the same entry point. Training checkpoints restore the sampler and random-number generator states. Do not run another training worker in parallel on the card.
