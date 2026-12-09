# Training assets, downloads and rebuild boundaries

This page distinguishes update-time assets from upstream build dependencies. A missing upstream source can block rebuilding a cache even when the existing cache is sufficient to train.

The adopted operational parameters and training/resume contract are maintained in [V35 Production](V35_PRODUCTION.md). This page owns asset dependency and rebuild provenance.

## Asset classes

| Asset | Needed to train from existing caches? | Needed to rebuild from source data? | Rebuild/source status |
|---|---|---|---|
| V18 `ccf_pool_cache.pt` | Yes, for both E and P | Yes | `exp/v18/style_bank.py::build_or_load_ccf_cache`; expects the clean per-style latent pool and frozen Test750 identities. A Git clone does not contain the latent shards or A0 production history needed to regenerate them. |
| V32 `cnx_stiefel_cache.pt` | Yes | Yes | `exp/v32_nodino/build_cnx_assets.py::build_or_load_cnx_assets`; decodes V18 latents with S10 and extracts frozen ConvNeXt. |
| V32 `k8_cnx417_bank.pt` | Yes for P and for adaptation A3-prior construction | Yes | Production V32 uses historical V20 core-index lineage. The new-domain builder instead selects each dataset's K=8 cores by k-NN-30 density in its own 417-D CNX features and writes `core_idx_per_style` into that dataset's bank; the historical V20 bank is not the adaptation A3 input. |
| V32 `ecore_raw_stats_cnx417.pt` | Yes for E | Yes | Produced with CNX features and fixed seed in the CNX builder. |
| V22 `pool_V22_clean.pt` | Yes for Production E | Yes | `exp/v28_unified/phase3_4_5.py::build_pool_v22_clean`; depends on V21 cache, V20 core bank, V22 teacher weights and exact training-image identities. The complete upstream closure is not present in Git. |
| Pool C | Yes for Production P at 15% | Yes | `exp/v28_unified/t3_reverse.py::build_t3_pool`; needs V18/V21 cache, V20/V22 teacher stack, selection model/features and input identities. Present local/4090 copies may be reused, but the full upstream recipe is not independently rebuildable from Git alone. |
| R5/P2A self-distilled teacher pool | Yes for the adapted E recipe | Yes | `python -m src.adapt.teacher` from the prepared new-data caches, that release's K8 bank/A3 priors and selected new P fixed_996. Its recipe/seed/config and pool must be backed up together. |
| A0 encoder | No for the per-update step when latent cache is complete | Yes, for RGB-to-latent/cache generation | `runs/a0/a0_encoder_only.pt`, art-finetuned weights; no public download URL is registered. Preserve the original checkpoint or verified backup. |
| S10 decoder | Required by Production E/P pixel bridge/SWD; also needed to build structure/CNX caches | Yes | `deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt`; in-repo checkpoint, use the canonical Git commit/file or verified machine copy. It is not a generic Hugging Face download. |
| ConvNeXt-Tiny feature weights | Required by Production E bridge/discriminator and P SWD; V32 cache rebuild | Yes | Official PyTorch model URL: `https://download.pytorch.org/models/convnext_tiny-983f1562.pth`. Expected SHA256 starts `983f1562`; the frozen feature extraction code defines the exact preprocessing/Stage-3 truncation. |
| VGG16 feature weights | Required by Production E bridge/discriminator and P SWD | No for existing precomputed caches, yes for Production pixel loss | Official PyTorch model URL: `https://download.pytorch.org/models/vgg16-397923af.pth`. Expected SHA256 starts `397923af`. |
| CSD-ViT-L referee | Not required for optimization | Required for the CSD-scored evaluation used here | Hugging Face repo `tomg-group-umd/CSD-ViT-L`, pinned revision [`5bc26a6fb0487f3f00a2a7313135103a005b1b67`](https://huggingface.co/tomg-group-umd/CSD-ViT-L/tree/5bc26a6fb0487f3f00a2a7313135103a005b1b67). Download the snapshot/file and preserve config; the correct model file is about 2.44 GB. |
| DINOv2-small referee | Not required for optimization | Required for the DINO report metrics | Hugging Face repo [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056), pinned to revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. Preserve snapshot config and processor files along with weights. |
| CLIP ViT-B/32 referee | Not required for optimization | Required for the CLIP report metrics | Hugging Face repo [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268), pinned to revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`. Loader uses `local_files_only=True`; preserve processor/tokenizer metadata. |
| R5 images | New-data E/P input | Already source images | 4090 shared source `/root/Workspace/WEAVE/datasets/r5/{train,test}/<style>/`. No repository-verified public URL for this exact curated set; copy actual five-style source directories and split identities. |
| P2A-256 images | New-data E/P input | Already source images | 4090 shared source `/root/Workspace/WEAVE/datasets/legacy256/images/{train,test}/<style>/`. Preserve original filenames, dimensions and source manifest. No repository-verified public URL for this exact subset. |

## Production build lineage

The sequence below describes asset ancestry, not a command to execute during documentation work. Concrete update-time closures are in [V35 Production](V35_PRODUCTION.md); current local path/hash presence is in the dated [asset manifest](../reproduction/ASSET_MANIFEST.md).

```text
identity-filtered five-style RGB + frozen Test750 identities
  -> A0 posterior-mean scaled latent; S10 decode for feature construction
  -> V18 balanced train_4400 / holdout_300 / Test750 C64,Y64 caches
  -> V19 fiber/analytic statistics and V20 historical KNN core lineage
  -> V22 teacher endpoints (7,500 E pairs) and Pool C real-target candidates
  -> V32 ConvNeXt/Stiefel Q32, K8 417-D bank, E raw stats
  -> P C2 3,500 updates; E 2,800 updates; S10B evaluation decode
```

V18, V22, Pool C and V32 outputs can be consumed from their current verified copies. A fresh clone cannot regenerate the entire historical chain from this repository alone: the V20 `core_knn_bank.pt`, portions of teacher/index provenance and exact upstream manifests are unavailable. The new-domain K8/A3 rule is separate: build each domain's K8 bank from its own CNX features and use those indices for that same cache's A3 priors; do not substitute the missing Production V20 bank or another domain's indices.

## Download commands for public model assets

Use a separate cache root and pinned revisions. The shell commands below download evaluation/feature assets only; they do not download weights for A0, S10, V35 E/P, Pool C, V18 caches or new-domain training images.

```bash
python -m pip install huggingface_hub
huggingface-cli download tomg-group-umd/CSD-ViT-L \
  --revision 5bc26a6fb0487f3f00a2a7313135103a005b1b67 \
  --local-dir /path/to/eval_cache/hf/csd-vit-l
huggingface-cli download facebook/dinov2-small \
  --revision ed25f3a31f01632728cabb09d1542f84ab7b0056 \
  --local-dir /path/to/eval_cache/hf/dinov2-small
huggingface-cli download openai/clip-vit-base-patch32 \
  --revision 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 \
  --local-dir /path/to/eval_cache/hf/clip-vit-base-patch32
curl -L https://download.pytorch.org/models/convnext_tiny-983f1562.pth \
  -o /path/to/eval_cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth
curl -L https://download.pytorch.org/models/vgg16-397923af.pth \
  -o /path/to/eval_cache/torch/hub/checkpoints/vgg16-397923af.pth
```

Set `WEAVE_EVAL_CACHE_ROOT=/path/to/eval_cache` for evaluation. The CSD/DINO/CLIP HF snapshots and PyTorch weights are evaluation dependencies; training of the V35-derived R5/P2A recipes used the frozen ConvNeXt/VGG/S10 files and prebuilt caches, not the CSD classifier.

## New-data asset build sequence

For a clean independent rebuild of an adaptation release:

1. Copy the resolved source trees and freeze file lists, bytes, SHA256, style labels and split parameters. R5 uses 1,000 source train images/style and 30 independent test images/style; P2A uses all available style training images and the same 30/style test set.
2. With CUDA on the intended build machine, invoke `python -m src.adapt.prepare --data-root <source>/train --styles <comma-list> --out <release> --stage cache --train-per-style <n> --hold-per-style 60 --device cuda:0`. The preparation module uses the V35 A0 encoder and S10 decoder to create scaled latents and `c_64/y_64`, then fits `luma_proj`.
3. Build ConvNeXt/Stiefel/K8/E-statistics from that cache: `python -m src.adapt.prepare --data-root <source>/train --styles <comma-list> --out <release> --stage cnx --core-bank <path-required-by-cli> --device cuda:0`. The new-domain KNN-density builder computes its own indices and writes them into `<release>/runs/v32_nodino/cache/k8_cnx417_bank.pt`; `--core-bank` is currently a required CLI argument but is not consumed by the `cnx` stage.
4. Build A3 priors using the K8 indices generated for this same dataset: `python -m src.adapt.prepare --data-root <source>/train --styles <comma-list> --out <release> --stage a3 --core-bank <release>/runs/v32_nodino/cache/k8_cnx417_bank.pt --device cuda:0`. Do not pass the unavailable historical V20 bank here because A3's indices must address the matching new-domain latent cache.
5. For R5 use `--train-per-style 880 --hold-per-style 60`. To recreate the completed P2A cache, use `--train-per-style 0 --hold-per-style 60`: zero means retain every post-hash training row for each style, producing the verified 9,357 train / 300 holdout cache. Freeze the ordered source identities and hash split so a rebuild preserves the same rows.
6. Train P using `configs/training/adapt_<name>_p.json`; create the new-data self-distilled teacher with `python -m src.adapt.teacher --cache ... --cnx-dir ... --a3 ... --pcore <fixed_996.pt> --out <teacher_pool.pt> --sources 1500 --batch 8 --steps 6 --device cuda:0`; then train E using its matching config. Keep each stage in tmux and run only one CUDA stage at a time per GPU.

`--stage all` is convenient only when recreating all assets on one prepared source set. Never use it over a release whose cache must be preserved. The missing V20 core bank and upstream teacher lineage prevent a full from-scratch V35 rebuild from raw images using only this checkout; current adaptation caches are rebuildable only while the verified base/referee assets and source images remain available.
