# HELIOS retained asset manifest

**Status:** canonical model and input keep-list for the 2026-12-13 closeout. Paths are repository-relative unless marked otherwise. This page lists retained roles; it reports physical presence and SHA only where explicitly verified. The frozen adopted identities are in [`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md), and cache lineage is in [`cache_registry.json`](cache_registry.json).

## Adopted model weights

| Role | Canonical path / location | Bytes | SHA256 | Status |
|---|---|---:|---|---|
| E00 post-hoc EMA | `runs/bundle_P00/ecore.pt` | 44,596,946 | `08ee440630b796dc5c8b81f04bcbd461c3f9e5dae0d30b606dbcffef0c79af35` | Local file and SHA rechecked 2026-12-13. Its directory's old `manifest.json` describes a V35 C2 release and does not describe this E00 file. |
| P11 post-hoc EMA | `@asset/models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt` under `WEAVE_ASSET_ROOT` | 178,215,700 | `5a175f4e281185fad53d48ea95d824ef2e3a2095a7493fa5472c517e3492e1e0` | E: authorized backup file exists and exact SHA was rechecked 2026-12-13. Local `runs/bundle_P00/pcore.pt` is P00 (`cb7dbaa...`), while `runs/deploy_3060/package/bundle/pcore.pt` is old C2 (`50bcbb...`). Neither is P11. |
| A0 encoder | `runs/a0/a0_encoder_only.pt` | 136,691,814 | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee` | Frozen RGB-to-latent encoder. |
| S10B decoder | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | 42,682,134 | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d` | Frozen decoder containing PQC. Use scaled latent `.18215` and `decode_s10` so PQC is applied once. |

E00 is a post-hoc snapshot EMA β=.994 from 29 online snapshots at 100-update intervals; it is an inference/initialization checkpoint, not a full resume. The only found complete E resume belongs to the separate R5 all-SWD-off arm and is not an E00 resume. P11 ran online-only with `resume_interval_updates=0`; neither core has an adopted exact resume. Both are now `WARM_START_VERIFIED_CPU`: an isolated one-update smoke completed, and a new resume with optimizer, RNG and sampler state was saved and reloaded. The [E receipt](../../configs/helios/e_core_warmstart_cpu_smoke_receipt.json) and [P receipt](../../configs/helios/p_core_warmstart_cpu_smoke_receipt.json) identify the smoke requests and outputs. CUDA training performance remains unverified.

## Fixed fitted conditions and training inputs

| Role | Canonical path | Identity / status |
|---|---|---|
| Q32/K8/E statistics/A3 canonical pack | `runs/v35_final/cache/final_cnx_assets.pt` | 93,538,335 bytes; local SHA `ce2c49dc4741a55c06b7efbf5ca6d1b4da21c27701f739f4af1452ae4618575a`; identity `HELIOS_E00_P11_WikiArt_final_condition_assets`. CPU verification matched source IDs/SIDs, fitted W, K8 feature/index fields and A3; recomputed Q32 max error .001953125 on 8 train and 8 test rows. |
| Compact inference tensors | `runs/v35_final/cache/v35_tiny_tensors.pt` | 51,117 bytes; SHA in verified 3060 bundle `1edbaee7b0adc481a9d9b024291fa640b442467db7b335714f28d2c86e84ef56`; fields `W_stiefel_cnx [384,32]`, `luma_proj.w [4]`, scalar `luma_proj.b`. |
| P11 K8 bank / K1 source | inside `final_cnx_assets.pt` (`bank.norm_417_all`, `bank.sub_raw417`, `bank.core_idx_per_style`) | Exact adopted fields and V18 row order verified. K1 inference condition is the arithmetic mean of adopted K8 prototypes. |
| A3 priors | inside `final_cnx_assets.pt` (`a3_priors`) | Rebuild from compact indices and matching V18 source passed within absolute tolerance `2e-7`; A3 application smoke was finite. |
| E00 teacher targets | `runs/v28_unified/pools/pool_V22_clean.pt` | 491,649,830 bytes; SHA `d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591`; 7,500 rows with `src`, `tid`, `same`, `hiC`, `hiS`. Retain as fixed source asset while the V20/V22 upstream lineage remains unavailable. |
| P11 Pool C targets | `deliver/checkpoints/helios_training_inputs/pool_c_p11_min.pt` | 39,957,731 bytes; SHA `0dc3186c1bbbd39c6f3201fd7a474a0731308dcd94d57b462ba72d62aa86f875`; 1,200 rows of `real_idx`, `tid`, `y16`, `z_real`. CPU consumer smoke verified exact extraction, source alignment and equality to the original `y_64`→`y16` transform. The old 463,970,065-byte input is superseded once the adopted P11 request is pointed at this file. |
| Training ConvNeXt / VGG | pinned public PyTorch model assets under `WEAVE_EVAL_CACHE_ROOT/torch/hub/checkpoints/` | ConvNeXt 114,419,221 bytes, SHA `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`; VGG 553,433,881 bytes, SHA `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0`. They may be shared with other projects, so prune only confirmed WEAVE-owned copies. |

## Source data and evaluation assets

Keep the unique ordered WikiArt source data/split manifest used by adopted training, plus the fixed task/reference identities and necessary frozen features. `eval_protocol/tasks_750.json` contains 750 ordered tasks (600 Cross600 and 150 Same150). The latest audit found only 29/150 current reference JPEGs match the old manifest hashes; the existing score cache has a separate frozen identity and must not be represented as regenerated from the changed JPEGs. Test750 is development data, not an untouched holdout. Report Cross600 and Same150 separately, and retain Same150 in the model path.

## Historical retirement boundary

The 14 untracked V6/V6-next checkpoints are marked `RETIRED_LOCAL_UNTRACKED` in [`deliver/checkpoints/MANIFEST.json`](../../deliver/checkpoints/MANIFEST.json), not in this canonical keep list. They total 34,811,669 logical bytes and have no current HELIOS consumer; physical deletion was blocked locally while old research utilities still contain static references. They are not a cold backup. Older V0–V34 model weights, optimizer/resume states, EMA trajectories, raw outputs and derived caches are retired after their information and current dependencies are extracted; historical metrics/configuration/code pointers remain in the [experiment ledger](../exp/EXPERIMENT_LEDGER.md) and [archive index](../archive/README.md).

## Runtime status

The local `runs/deploy_3060/package/` is an accepted historical deployment bundle containing earlier E/C2 weights, not adopted E00/P11. Do not use its acceptance report or filenames as current model proof. The submitted paper bytes remain `SUBMITTED_BYTES_UNVERIFIED`; that uncertainty does not block retirement of historical training assets.
