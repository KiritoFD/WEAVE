# Three-machine training backup plan

This plan is being updated from the live two-machine disk audit on 2026-12-09. The mandatory cleanup/retention decisions are listed in [CLEANUP_AND_RETENTION_20261209.md](CLEANUP_AND_RETENTION_20261209.md). **No copy/backup has been executed yet.** Do not write into, pause or remove anything from the active 4090 tmux queue or its release/source trees during the audit.

## Three-machine state

| Machine | Read-only observed state | Important gaps |
|---|---|---|
| Local `G:\WEAVE` | V35 caches, checkpoints, A0, S10, Pool C and deploy bundle exist. `G:` has about 129.5 GiB free. The new-data image trees are not present under this checkout. | `runs/v20/cache/core_knn_bank.pt` is missing; local adapted image data is absent. Referee weights are under sibling `G:\eval_cache`, not inside Git. |
| 4090 `7a9405e8fb76` | RTX 4090 UUID `GPU-479cbf27-7957-1ecf-37ed-b31fd8efa3ab`; Workspace NVMe 3.5 TB total / 3.0 TB used / 274 GB free. Root overlay has only 60 GB free (97% used). `WEAVE` occupies 349 GB, including `runs` 332 GB, `runs/v35_final` 151 GB, `runs/r5_scratch_search` 40 GB and `runs/r4_recipe_tuning` 32 GB. R5/P2A releases occupy 13 GB / 9.6 GB and symlink multiple source/cache roots back into canonical `WEAVE`. | Do not tar/copy whole release trees with symlinks dereferenced. Keep bulky archive and research files on Workspace NVMe; avoid filling root overlay. Active tmux/locks remain untouched. |
| 3060 `USER-20250629DN` | `I:\Latent_Style\WEAVE` is about 181.1 GB; I: total about 480.5 GB with 40.87 GB free. RTX 3060 has 11.0 GiB free at the prior process audit; no training/eval process, only unrelated CPU caption viewer. V35 deploy bundle contains valid E/P/A0/S10/K8/A3/ConvNeXt weights. P checkpoint, V18/CNX caches, V22, A0, S10 and all three pinned HF referees exist. | Pool C missing; canonical E checkpoint path is 0 B although deploy bundle E is valid. No tmux inspection available on Windows. Exact destination capacity must include transfer staging/headroom. |
| Local workstation | `G:\WEAVE` occupies 109.0 GB; `G:\eval_cache` occupies 7.1 GB. G: has approximately 139.1 GB free and I: approximately 188.1 GB free in the current local Windows snapshot. | Need exact V35 closure manifest and both 3060/4090 destination mapping before the first copy. |

## Backup closure selection

The primary closure is the adopted V35 Production recipe: source identities and the 4,400-row training pool; V18 latent/structure/luma and Test750 caches; V32 Stiefel/K8/E stats; original V22 E teacher and Pool C P targets; A0/S10 and ConvNeXt/VGG frozen weights; selected V35 E/P checkpoints plus configs, source code identity, logs and full resume state where available; referees and protocol assets for later Test750 validation. Preserve any R5/P2A adaptation evidence as a separate optional closure, not as the organizing recipe. Do not merge the two new-domain teacher pools or confuse them with V22.

The larger deploy/research closure adds V35 P-Core C2, E-Core Final, A0, S10B, Pool C, V22 teacher pool, V18 test750 structure cache, shared referee weights (CSD/DINO/CLIP/ConvNeXt/VGG), and selected source data. The cache inputs are backed up even where an adaptation config did not sample them, so the destination can run V35 Production as well as the domain recipe after its missing pieces are supplied.

| Payload | Observed/planned bytes | Notes |
|---|---:|---|
| V35 training core | 4,559,765,956 B | Exact sum of E/P weights, V18 train cache, V32 train CNX/K8/E stats, V22 teacher, Pool C, A0/S10, VGG/ConvNeXt. Excludes code/config manifests and Test750. |
| Test750 and referees | 3,303,759,498 B plus task/reference metadata | CSD 2,438,228,893 B; DINO 88,249,960 B; CLIP 605,247,071 B; V18 test structure 172,033,574 B. Needed for full Test750 reproduction; CSD is evaluator-only, not train-time. Preserve pinned HF snapshot metadata and blobs. |
| Training + evaluation core | 7,863,525,454 B before source/config/protocol manifests | Exact sum of rows above; install/package and curated raw source images excluded. |
| 3060 missing/invalid | Pool C absent; E canonical path 0 B | Pool C must be copied from a verified source to make V35 P recipe complete. Restore E canonical location from the 44,586,942 B deploy E after verifying its hash. |

The 4090 audit found canonical CSD/DINO-small/CLIP snapshots under `/root/Workspace/WEAVE_VAE/eval_cache` (also exposed through `/root/Workspace/eval_cache`); ConvNeXt/VGG are under `/root/.cache/torch/hub/checkpoints/`. 3060 has all three pinned referees under `I:\Latent_Style\eval_cache\hf`, and ConvNeXt/VGG under `I:\Latent_Style\eval_cache\torch\hub\checkpoints`. HF snapshot files point to content-addressed blobs: preserve both data and snapshot metadata. VGG19/DINO-B/CLIP-L and partial `.part` downloads are not in the pinned V35 closure.

High-risk provenance anomaly: in the P2A release, `runs/v28_unified/pools/pool_V22_clean.pt` has the same SHA256 and 491,650,233-byte size as `runs/adapt_p2a/teacher_pool.pt`, while canonical V35 `WEAVE/runs/v28_unified/pools/pool_V22_clean.pt` has a different SHA256. The P2A E config names its custom teacher pool, but this release-local V22 path must be preserved as-is and excluded from V35 closure until its lineage is resolved. R5's self-distilled pool also has a separate hash. No cleanup or deduplication is authorized by this finding.

## Destinations and verification gate

- Local: `G:\WEAVE\backups\training_v35_20261209\` (on `G:`, currently about 139.1 GB free; directory checked absent).
- 3060: `I:\Latent_Style\WEAVE_TRAINING_BACKUP_20261209\` (I: has 40,873,373,696 B free in the latest full disk audit; destination directory was not yet created).
- 4090 source-of-truth: keep existing release/run files and the shared image roots; do not “tidy” or delete after copying.

The reviewed document precedes the backup execution. Before each machine write, generate a selected-file manifest with absolute resolved source path, relative archive path, bytes, mtime, SHA256 and source symlink target; calculate exact total; check free space and active processes; write each dataset into a new destination with a fresh manifest; then re-read hashes/bytes at the destination and report mismatches. Preserve a source→backup mapping. Never use `mv` across machines, never overwrite an existing verified backup, and never delete source files as part of backup. Backup artifacts are outside Git; Git tracks the recipe, selection manifest schema, logs and receipt only.
