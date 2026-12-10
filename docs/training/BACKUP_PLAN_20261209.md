# Training backup closure and acceptance

Updated 2026-12-10; filename retained for existing links. The workstation backup and its copy to the 3060 HDD are **verified**. This page owns backup scope and recovery limits; [retention](CLEANUP_AND_RETENTION_20261209.md) owns asset hashes/deletion decisions, and the [single progress record](../exp/WEAVE_CLEANUP_PROGRESS_20261210.md) owns dated machine snapshots and execution receipts.

## Accepted destinations

| Copy | Location | Acceptance |
|---|---|---|
| Workstation V35 payload | `G:\WEAVE\backups\training_v35_20261209\payload` | 7,113 files / 5,801,832,416 B; manifest size/SHA verification reported zero mismatches on 2026-12-09. |
| Workstation R5 recovery selection | `G:\WEAVE\backups\retest_r5_20261209` | P00/P04/E00/E01 complete resumes with their manifest and cleanup receipt; separate from Production weights. |
| 3060 physical archive | `F:\WEAVE\backups\training_v35_20261210` | 2026-12-10 05:22 +08: 7,119 manifest items / 10,189,586,679 B passed path, size and SHA checks. Includes the 7,113-file payload plus 6 resume/manifest/receipt items. |
| 3060 I: entry | `I:\Latent_Style\WEAVE\backups\training_v35_20261210` | Junction target read back as the F: archive above; this is one physical copy, not two. |

The 10,194,230,109 B transfer ZIP matched the workstation SHA `fd057f8199f6351d651941d2502726bc3555226810c63036787f78a2510ff94f`. Python ZIP extraction passed CRC and the existing per-file manifests; the transit ZIP was then deleted. The extracted archive and its verification receipt remain on the HDD; a receipt also resides in the I: WEAVE `.maintenance` directory. Counts above describe verified manifest items, not every later receipt file in the directory. No retransmission or repeated source hashing is needed for this acceptance.

The older `I:\Latent_Style\WEAVE_TRAINING_BACKUP_20261209` was a different, unverified 15.24 GB tree: 1,317 expected items matched by path/size, 5,074 differed and 722 were missing. It was copied after that audit to `E:\WEAVE_COLD_ARCHIVE_20261210\WEAVE_TRAINING_BACKUP_20261209` and removed from I: only after the copy check; it remains unverified and is not counted as a valid backup. The accepted backup is the F: archive above. Earlier reports of missing Pool C, an empty canonical E path and a removed temporary destination describe that earlier state; they do not describe the accepted F: archive or authorize overwriting live paths.

## What the V35 closure preserves

The organizing recipe is [V35 Production](V35_PRODUCTION.md): the 4,400-row training pool; V18 latent/structure/luma and Test750 caches; V32 Stiefel/Q32, K8 and E statistics; original V22 E targets and Pool C P targets; A0/S10 and ConvNeXt/VGG weights; selected E/P inference weights; code/config snapshots, source identities and protocol manifests. Full training resume is preserved only where explicitly included. R5/P2A adaptation pools and evidence are separate lineages and remain frozen.

The following 2026-12-09 selection accounting explains the closure; it is not the final archive size:

| Component | Bytes | Boundary |
|---|---:|---|
| V35 training core | 4,559,765,956 | E/P, V18 train cache, V32 CNX/K8/E stats, V22, Pool C, A0/S10, VGG/ConvNeXt; excludes code/config and Test750. |
| Test750 protocol assets | 172,894,019 | Structure cache 172,033,574 B plus tasks/references and cached reference features 860,445 B. |
| Raw train/test images | 571,003,072 | 5,000 `distinct5_512/train` images (527,527,365 B) and 150 `data/test` sources (43,475,707 B). |
| Above three components | 5,303,663,047 | Excludes code/manifests, environment and evaluator-only weights. |
| Optional evaluator weights | At least 3,303,759,498 | CSD, DINO-small and CLIP-B/32; not part of this training payload. |

The 5,000 training images and 150 Test750 sources matched the 4090 image manifests by path, bytes and SHA. Code provenance is weaker: `4090_runtime_source_files.json` records historical source paths without per-file hashes; the payload contains the workstation code snapshot, not proof of byte-identical historical 4090 training code. The upstream V20 bank was absent from the audited closure; retained Production caches do not establish that the full ancestral cache chain is reconstructable.

## Recovery boundaries

- Use the accepted archive's manifest paths and the [asset/rebuild guide](ASSETS_AND_REBUILD.md); copying a closure does not install an environment or validate a deployment. Selected final EMA weights alone cannot restore optimizer/RNG state.
- CSD/DINO/CLIP are evaluator-only and were excluded. The 2026-12-09 audit located them under 4090 `/root/Workspace/WEAVE_VAE/eval_cache` (also exposed as `/root/Workspace/eval_cache`) and 3060 `I:\Latent_Style\eval_cache\hf`; these are dated observations, not a new availability check. VGG/ConvNeXt training weights are included; public download sources are in the rebuild guide.
- The P2A release-local `runs/v28_unified/pools/pool_V22_clean.pt` is 491,650,233 B and matches its own teacher pool (`5030b680…`), unlike canonical V35 V22 (`d572da49…`, 491,649,830 B). Preserve it, exclude it from the V35 identity and never merge pools by filename. R5's self-distilled pool is also independent.
- Keep 4090 source assets, active services/queues, frozen runs and verified backups unchanged. Do not dereference whole release symlink trees into a backup or infer permission to delete a source from successful copying. Workstation G: and 3060 I:/F: are distinct machines and volumes.
