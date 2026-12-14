# HELIOS training assets and cache rebuild

**Status:** current dependency/build contract for HELIOS E00+P11. This page owns cache lineage and rebuild commands; model identity and trainability status are owned by [V35_PRODUCTION.md](V35_PRODUCTION.md). Current file verification is in [ASSET_MANIFEST.md](../reproduction/ASSET_MANIFEST.md).

## Asset classes

| Role | Current consumers | Canonical input or build source | State and policy |
|---|---|---|---|
| Adopted E/P weights | inference only | E00 `runs/bundle_P00/ecore.pt`; P11 `@asset/models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt` | `KEEP_FINAL`; scratch training starts from random initialization and does not consume adopted weights. |
| A0 encoder / S10B decoder | RGB encode/decode, cache builder, E loss bridge | `runs/a0/a0_encoder_only.pt`; `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | `KEEP_FINAL`; S10 latent scaling is .18215 and decoder PQC runs once. |
| Ordered source images and split manifests | latent and structure cache build; teacher/pair lineage | WikiArt fitting inputs, frozen holdout/task IDs, preprocessing/source manifest | `KEEP_SOURCE`; preserve originals and order. Do not replace identity based on filename or a new encoder pass. |
| V18 latent/structure cache | both E/P training, structure/Y16 inputs | `exp/v18/style_bank.py::build_or_load_ccf_cache`; portable new-domain builder `src.adapt.prepare` | Current files are local caches; rebuilding exact adopted WikiArt data requires the frozen source and A0/S10 versions. Treat existing bytes as derived cache only after builder parity and full input identity pass. |
| Luma projection | E/P Y16 and A3 | fit from matched training latents and `y_64` via `exp.v18.structure::fit_latent_luma_proj` | Small fitted tensor; retain as `KEEP_SOURCE` if exact training source/order cannot reproduce adopted values. |
| Q32, CNX and E raw statistics | E conditioning; P Q32 conditioning and K8 style bank | canonical `runs/v35_final/cache/final_cnx_assets.pt`; historical producer `exp/v32_nodino/build_cnx_assets.py::build_or_load_cnx_assets` | Current canonical pack is 93,538,335 bytes, SHA `ce2c49dc4741a55c06b7efbf5ca6d1b4da21c27701f739f4af1452ae4618575a`; exact source-order and feature/index field comparisons passed, recomputed Q32 max absolute difference was .001953125 on an 8+8 sample, A3 finite smoke passed. It drops redundant CNX gray activation tensors. Original V20 index source remains missing, so only this adopted fitted pack is exact. |
| K8 bank and `core_idx_per_style` | P training and inference style routing | same canonical pack, 417-D Oklab(27)+Haar(6)+ConvNeXt Stage-3 RGB mean(384) | Exact adopted indices, `norm_417_all`, and `sub_raw417` comparisons passed. Final inference derives K1 mean from adopted K8 prototypes. Never substitute new-domain indices. |
| A3 priors | E→A3→P inference | same canonical pack; historical producer is `exp/v34_frontier/` | `rebuild-a3` from compact bank indices and V18 source matched the retained priors within absolute tolerance 2e-7. Keep exact fitted priors. |
| E teacher pool | E training target | Historical producer `exp/v28_unified/phase3_4_5.py::build_pool_v22_clean` | Preserve only adopted E00's required target rows/identity when original teacher lineage cannot be rebuilt. A fresh approximate teacher pool is not byte- or target-equivalent. |
| P Pool C | P training, 15% target fraction | compact current input: `deliver/checkpoints/helios_training_inputs/pool_c_p11_min.pt`; historical producer `exp/v28_unified/t3_reverse.py::build_t3_pool` | `FIXED_SOURCE_ASSET`. It preserves exact `real_idx`, `tid`, `z_real`, and the original loader's `y_64`→`y16` transform as half-precision `y16`; row alignment, CPU consumer smoke and equality to the old transform passed. The 39,957,731-byte compact asset replaces 463,970,065 bytes for this consumer. Preserve IDs; do not use R5/P2A pools or assume another same-named Pool C is interchangeable. |
| Training feature dependencies | E pixel bridge/discriminator, P production SWD | pinned ConvNeXt-Tiny and VGG16 PyTorch weights | Public fixed weights may be downloaded by checksum; leave shared caches in place unless their WEAVE-only ownership is confirmed. |
| Evaluation refs | measurement only | frozen `tasks_750.json`, `references_v1.json`, reference features, referee model revisions and CSD prototypes | Separate from training assets. Test750 is development, not blind holdout. Existing RGB/reference byte mismatch is explicitly recorded in the asset inventory. |

The machine-readable cache ledger is [`docs/reproduction/cache_registry.json`](../reproduction/cache_registry.json). It describes current producers/consumers, expected keys, command, status and retention. The older V18/V32 names identify code lineage, not permission to preserve their entire historic directories or model families. `src.train.core.assets.load_r5_cnx_training_assets(core=..., canonical_assets=True)` reads only adopted train fields from the compact pack. Before retiring the 1.10 GB historical CNX file and its small duplicates, make the scratch E/P requests consume the compact pack and pass their isolated config check and scoped train smoke.

## Packaged source-image scope

The standalone package retains exactly the ordered V18 training-source closure (4,400 fit + 300 holdout rows), not all 5,000 curated candidates or the full 10,545-image WikiArt tree. Identity resolution maps 2,745 rows to curated D5 images and 1,955 to selected numeric-ID WikiArt source files; four duplicate SHA contents yield 4,696 unique training images. It also retains 150 ordered Test750 sources and 150 current reference images, for 4,996 unique source/evaluation contents overall. The 121/150 current reference files whose bytes differ from the frozen manifest remain labeled as current RGB and are never substituted for the frozen scoring features. The original F1 Artist-Holdout source/spec file is absent from this checkout; its SHA/report evidence is retained, but the package does not claim to contain those raw sources.

## Build contract

The portable `src.adapt.prepare` CLI supports staged cache, CNX and A3 work for a five-style *new dataset*. From repository root, the command form is:

```bash
python -m src.adapt.prepare \
  --data-root /path/to/data/train \
  --styles Early_Renaissance,Impressionism,Minimalism,Rococo,Ukiyo-e \
  --out /path/to/isolated-release \
  --train-per-style 880 --hold-per-style 60 \
  --core-bank /path/to/isolated-release/runs/v32_nodino/cache/k8_cnx417_bank.pt \
  --device cuda:0 --stage cache
```

Then build the feature bank with the same arguments and `--stage cnx`, followed by A3 with `--stage a3`. The CLI still requires `--core-bank` for the CNX stage although that stage does not consume the argument. The CNX rebuild uses a k-NN-30 density selector in its 417-D space; this is a new-domain recipe, not exact V20 WikiArt reconstruction. Do not pass the historical missing V20 bank unless the data identity matches.

`scripts/maintenance/v18_cache.py` is the current explicit V18 builder/verification CLI. A bounded CPU smoke of the structure stage, reading two ordered latent rows from the canonical V18 training cache and writing to a separate empty output directory, passed with source order preserved, C64 max absolute difference `0.00390625` and Y64 `0.00146484375`. The actual command is in the [machine registry](../reproduction/cache_registry.json). This only validates the latent-to-structure consumer stage; the full A0 RGB-to-latent build and the 750-row Test750 structure build were not run. The full builder uses `exp.v18.style_bank::build_or_load_ccf_cache` with explicit output root via the CLI, but still depends on the exact WikiArt source pool, A0/S10 and fixed Test750 identity. `exp.v32_nodino.build_cnx_assets::build_or_load_cnx_assets` loads the old full cache if all three outputs exist; on cache miss it requires the missing V20 core index. The current final pack has a separate verification receipt and does not make the full V18 latent cache byte-rebuildable. Neither historical builder may silently read an archive or another dataset's bank.

## Required verification before retiring current cache

Build into a fresh, isolated output directory. Check ordered source IDs, split sizes, shape, dtype and finite values for `z`, `sid`, `c_64`, `y_64`, `q32`, K8 indices, E raw statistics and A3 priors. Compare fitted small tensors to the adopted values under a declared tolerance, and verify training consumers resolve only the canonical assets. A small builder smoke proves only that sample path; before deleting a full adopted cache, establish complete source/order identity or preserve its minimal canonical non-regenerable input/tensor. Never overwrite final model weights during recovery smoke.

Full from-source reconstruction is not currently established merely by the presence of current caches. The historical V20 core bank and parts of V22 teacher/index lineage are missing. Keep that limitation local to those stages; it does not block retiring unrelated checkpoints and raw outputs after distilling their experimental information.
