# V35 Production training recipe

This is the adopted closed-set five-style recipe. The detailed scientific evidence remains in the linked component handoffs; this page condenses the operational contract used for training and backup.

## Training chain

```text
clean five-style RGB pool + task/reference identities
  -> A0 posterior-mean latent, scaled by 0.18215
  -> V18 train/holdout/test structure and luma cache
  -> V19/V20 training-only fiber/core-bank lineage
  -> V32 ConvNeXt Stiefel Q32, K8/417-D bank, E raw statistics
  -> V28 V22-clean two-tier E teacher pool + Pool C real-target pairs
  -> P-Core C2 Flow Matching, 3,500 updates
  -> E-Core V22 hiC/hiS distillation, 2,800 updates
  -> fixed Test750 scoring with independent referees and S10B
```

E and P are separate models. P's training target is a real latent flow-matching velocity; it is not trained to regress V22 teacher images. E learns the source-to-target-strength mapping from consistent hiC/hiS teacher endpoints. Pool C contributes reverse real-art pairs to P. A3 is an inference startpoint transform, not a third trained model.

## Adopted settings

| Core | Production identity | Objective and optimizer | Schedule | Fixed published EMA |
|---|---|---|---|---|
| E-Core | `UnifiedHybridUNet`, 11,131,268 parameters; V32/V35 lineage | Huber β=.06 + 0.20 Haar HF; pixel bridge weight .38 through frozen S10/VGG/Oklab/ConvNeXt/Haar; Moments, GSS, LCN and conditional Patch GAN are enabled. Production also enables VGG and ConvNeXt/RGB Patch-SWD. AdamW G LR 4.5e-4, D LR 2e-4; betas (.5,.99). | 2,800 updates; effective batch 96; micro 32×3; pixel micro 4; warmup 150; min LR ratio .08; grad clip G/D 1.5/2.0; GAN starts at 350 and ramps over 300 updates. | β=.994 |
| P-Core C2 | `PCoreSLFUNet`, 44,540,532 parameters, base 208 / condition 384 / style 417-D | Noise-to-data Flow Matching; Pseudo-Huber δ=.05 + Y16 coefficient .10; 109 self-pairs + 19 Pool C targets in effective batch 128. Pool C fraction .15. AdamW LR 3e-4, betas (.9,.99), weight decay 1e-4. Production endpoint Patch-SWD remains enabled. | 3,500 updates; effective batch 128; warmup 200; cosine floor 2e-5; gradient clip 1.0. Historical micro was tier-dependent; C2 checkpoint report did not record the runtime micro. | β=.996 |

Both use BF16 autocast. P's C2 report records 44.34 minutes and peak allocated 7.248 GiB on its recorded run; E's source/config lineage is described in the E handoff. Do not convert these historical timings to other machines or batches.

## Required assets by phase

| Phase | Minimum inputs read by that phase | Role |
|---|---|---|
| P update loop | `runs/v18/cache/ccf_pool_cache.pt`; `runs/v32_nodino/cache/cnx_stiefel_cache.pt`; `k8_cnx417_bank.pt`; `runs/v28_unified/pools/pool_C.pt`; VGG/ConvNeXt/S10 for Production SWD; source code/config and step0 or resume state | 4,400 training latents/conditions, Q32/K8, 15% real target pairs, frozen image-space referee/bridge. |
| E update loop | V18 cache; CNX Stiefel training Q32 and E raw statistics; `pool_V22_clean.pt`; VGG/ConvNeXt/S10 for the production pixel/discriminator losses; source/config and step0 or resume state | 4,400 source rows, fixed two-tier teacher targets and frozen bridge/discriminator assets. |
| Full asset rebuild | original identity-filtered image pool, A0, S10, task/reference lists, DINO/V21/V22 teacher lineage, V20 core bank, VGG/ConvNeXt, build code and manifests | Recreates latent/cache/teacher ancestry. This full chain is not currently self-contained: V20 `core_knn_bank.pt` is absent and some historical upstream manifests/weights are not distributed. |
| Test750 evaluation | tasks/reference manifests, E/P checkpoint(s), A0, S10, CSD/DINO/CLIP/LPIPS referee stack and reference features | 750 ordered tasks = Cross600 + Same150; Same tasks must run through the model. |

The exact path and current-worktree presence audit is [ASSET_MANIFEST.md](../reproduction/ASSET_MANIFEST.md). The exact CLI/dataclass parser contract is [TRAINING.md](../reproduction/TRAINING.md); scientific evidence and caveats are [E-Core](../system/final/01_E_CORE.md), [P-Core](../system/final/02_P_CORE.md), [system/reproduction](../system/final/03_SYSTEM_AND_REPRODUCTION.md) and [tuning evidence](../system/final/04_EVIDENCE_AND_TUNING.md).

## Commands and what they prove

```powershell
python train.py --config configs/training/e_core_v35.json --check
python train.py --config configs/training/p_core_v35.json --check
```

These are example requests that validate the current parser, resolved asset paths and callable trainer contracts. They do not reproduce the original run byte for byte. Removing `--check` launches CUDA work. Formal E/P EMA files omit optimizer, scheduler, online weights and RNG/sampler state; use them for initialization/inference, not exact optimizer continuation. To reproduce a new training run, freeze a unique run name, explicit JSON, source manifest, complete assets and full resume state before launch.
