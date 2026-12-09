# R5-WikiArt and P2A-256 adaptation recipes

These are adaptations of the adopted V35 recipe to two new five-style domains. They use the existing V35 E/P trainer entry points and model families, preserve the defining core objectives and update budgets, and replace the original WikiArt inputs with domain-specific caches and supervision. Each run starts from a fresh step-zero initialization and its own new-domain teacher/cache ancestry, so the outputs are V35-derived adaptation checkpoints rather than exact reproductions of the original V35 Production run.

## Recipe inheritance and adaptation boundary

| Recipe component | V35 parent | R5-WikiArt / P2A-256 adaptation | Status |
|---|---|---|---|
| Trainer/model lineage | Mainline V35 E-Core and P-Core C2 through the `src/train/train.py` JSON dispatcher | Same V35 trainer functions and model families, with isolated per-domain caches, outputs and resume state | Inherited |
| P objective | Flow Matching, Pseudo-Huber δ=.05, Y16 coefficient .10 and Q32 conditioning | Same model/objective family; 3,500 updates; the resolved P run config sets `pool_c_fraction=0.0` and disables S10 endpoint SWD with `first6` policy | Objective family inherited; target mixture and SWD are adapted. `adapt_r5.json` / `adapt_p2a.json` scaffold files show `pool_c_ratio=0.2` but are not the resolved P execution requests. |
| E objective | V35 teacher endpoint, pixel bridge, Moments, GSS, LCN, Patch-SWD and GAN framework | Same E trainer/framework; 2,800 updates; dataset-specific self-distilled P teacher; Patch-SWD, GSS and GAN disabled; Moments and LCN retained | Framework inherited; supervision and loss gates adapted |
| Optimizer/runtime | P AdamW 3e-4, effective batch 128, warmup 200; E AdamW 4.5e-4, effective batch 96, warmup 150, pixel micro 4; BF16 | Same optimizer, effective batch, warmup and LR; microbatch changed to 16 on 4090 | Hyperparameters inherited; microbatch is hardware adaptation |
| Selected EMA | P fixed .996; E fixed .994 | Same selected tracks; six fixed/ramp tracks are also saved | Inherited |
| Data ancestry | Canonical V35 WikiArt cache, V22 E teacher and Pool C P targets | Per-domain A0/S10 cache, new CNX/K8 bank and A3 priors; E teacher pairs generated from that domain's selected P checkpoint | New-domain supervision |

`P2A-256` names the source image domain and resolution. The trainer still receives 512px A0/S10 assets under the V35 tensor contract; it is not a native-256px model.

## Data split used by the completed runs

| Dataset | Style order | Train rows in V18 cache | Holdout rows | separate Test750 images |
|---|---|---:|---:|---:|
| R5-WikiArt | Cubism, Expressionism, Pop_Art, Romanticism, Symbolism | 880/style = 4,400 | 60/style = 300 | 30/style = 150 |
| P2A-256 | Hayao, cezanne, monet, photo, vangogh | 1,581 / 770 / 869 / 5,597 / 540 = 9,357 | 60/style = 300 | 30/style = 150 |

R5 uses 880 train and 60 holdout rows per style. P2A uses every post-hash training row and 60 holdout rows per style; its `/photo` source is much larger, so that style contributes 5,597 training rows. The 9,357/300 counts are verified from the completed P2A V18 cache. The independent 750-task board for each dataset remains 150 sources × 5 target labels = Cross600 + Same150.

Canonical source images are on the 4090 shared workspace, outside the release: R5 `/root/Workspace/WEAVE/datasets/r5/{train,test}/<style>/`; P2A `/root/Workspace/WEAVE/datasets/legacy256/images/{train,test}/<style>/`. Release views under `datasets/adapt/<name>/curated` and flattened `photo` contain symlink aliases. Back up resolved source files, not duplicate aliases.

## Observed run requests

All four cores used seed 20261208, scratch step0, cuda:0, effective P batch 128 and E batch 96. The P core used micro 16, 3,500 updates, AdamW 3e-4, 200-step warmup, EMA .990/.994/.996/.998/.999 plus ramp .998; E used micro 16, pixel micro 4, 2,800 updates, AdamW 4.5e-4, 150-step warmup, EMA .990/.992/.994/.996/.998 plus ramp .998. The selected P checkpoint is fixed_996; selected E is fixed_994.

Per-run `status.json` records report 3,500 P updates and 2,800 E updates, with peak VRAM 4.626 GiB (P) and 12.696 GiB (E). `train_min` is 26.67 (R5 P), 26.59 (P2A P), 20.45 (R5 E) and 20.53 (P2A E restart). All four selected runs report `TRAINED`; the earlier P2A E attempt remains `FAILED`.

## Differences from V35 Production

| Component | V35 Production | R5/P2A actual scratch setting | Interpretation |
|---|---|---|---|
| P data | balanced `train_4400`, plus 15% Pool C | new dataset cache; `pool_c_fraction=0.0` | Pure self-paired P. Pool C file is copied in the release layout but the configured update path uses none. |
| P image objective | S10 endpoint Patch-SWD on | `disable_s10_swd=true`, `swd_policy=first6` | Cost/recipe ablation; not Production P objective. |
| P core objective | Flow + Pseudo-Huber + Y16 | same family and 3,500-step budget | V35-derived P objective on new latent/condition distribution. |
| E teacher | external V22 clean teacher targets | 1,500-source × 5-target self-distillation from the newly trained P, two hiC/hiS regimes | New teacher ancestry, not V22 supervision. Teacher pools have same row count/bytes, but hashes differ; retain separately. |
| E enabled losses | Production includes Patch-SWD, Moments, GSS, LCN and GAN; VGG/CNX feature losses and discriminators as specified | Patch-SWD off; Moments on; GSS off; LCN on; GAN off. The config's VGG discriminator flag is true, but the trainer gates both VGG/CNX discriminators off when GAN is disabled; VGG features still support Moments. | Several loss factors differ together. Do not attribute a metric difference to one switch. |
| E schedule/model | V35 E 2,800 updates, EMA .994 | same model family, update count and selected EMA | New random initialization and new data/teacher pool. |

Resolved request SHA values recorded in the 4090 run statuses: R5 P `bca5b6c71843c8de7b334134844727cec68ec076ea2bc200a0dc7b25e29ae640`, R5 E `f16cf8a62e0862953e52ae109974cd7379f0669f58b3cc741531234bffcd459f`; P2A P `8c48d6226a1bcec2686752dfc93fefe6cea274a056ec2526973da07154e9584a`; P2A E restart `d7ece6b5ca90e3bc077596fffdb02526fa1545ce89352bf94922468112342eca`. P2A E restart uses `runs/adapt_p2a/ops/e_restart_20261209.json` and run name `adapt_p2a_e_restart_20261209`. The older P2A E request SHA `ae6db64e2ac7877109ff6227e15df825cd7cf4dc4e66365f8ec8b882a540be61` is preserved as `FAILED`, separate from the checkpoint used for evaluation.

P2A P uses the same V35-derived adaptation switches and seed as R5 P, but it has its own resolved config SHA above. E teacher-pair selection uses fraction 1.0 and seed 20261130. Each dataset's A3 priors are recomputed using that dataset's own cache and K8 `core_idx_per_style`; the historical V20 core bank is not reused.

## Run locations and recorded results

4090 release roots: `/root/Workspace/WEAVE_ADAPT_R5` and `/root/Workspace/WEAVE_ADAPT_P2A`. Selected model outputs:

- R5 P: `runs/adapt_r5/adapt_r5_p/p/adapt_r5_p/fixed_996.pt`
- R5 E: `runs/adapt_r5/adapt_r5_e/e/ecore/adapt_r5_e/fixed_994.pt`
- P2A P: `runs/adapt_p2a/adapt_p2a_p/p/adapt_p2a_p/fixed_996.pt`
- P2A E: `runs/adapt_p2a/adapt_p2a_e_restart_20261209/e/ecore/adapt_p2a_e_restart_20261209/fixed_994.pt`

The 2026-12-09 18:25 operations note is a **historical snapshot**, not a live queue status; use [recorded results](../ablation/ADAPT4090_RESULTS_20261209.md) for the final nine-arm summaries. The reports state that all arms were scored on 750 ordered tasks, Cross600/Same150; the full PNG/features/checkpoint delivery package is still not locally verified. Current process/service status must be checked before any future operational action, without touching the frozen R5/P2A queue or assets.
