# Three-machine training backup plan

This plan is being updated from the live two-machine disk audit on 2026-12-09. The mandatory cleanup/retention decisions are listed in [CLEANUP_AND_RETENTION_20261209.md](CLEANUP_AND_RETENTION_20261209.md). The workstation backup has been executed and verified; the 3060 copy is deferred. Do not write into, pause or remove anything from the active 4090 tmux queue or its release/source trees during any follow-up audit.

## Three-machine state

| Machine | Read-only observed state | Important gaps |
|---|---|---|
| Local `G:\WEAVE` | V35 caches, selected E/P, A0, S10, Pool C, VGG/ConvNeXt and the 5,000-image `distinct5_512` training set exist. G: has approximately 133.1 GB free after backup staging. | Pinned CSD snapshot is absent locally; CSD is evaluator-only, not a V35 update-time asset. V20 core bank is absent locally, so original upstream cache ancestry cannot be rebuilt here. |
| 4090 `7a9405e8fb76` | RTX 4090 UUID `GPU-479cbf27-7957-1ecf-37ed-b31fd8efa3ab`; Workspace NVMe 3.5 TB total / 3.0 TB used / 274 GB free. Root overlay has only 60 GB free (97% used). `WEAVE` occupies 349 GB, including `runs` 332 GB, `runs/v35_final` 151 GB, `runs/r5_scratch_search` 40 GB and `runs/r4_recipe_tuning` 32 GB. R5/P2A releases occupy 13 GB / 9.6 GB and symlink multiple source/cache roots back into canonical `WEAVE`. | Do not tar/copy whole release trees with symlinks dereferenced. Keep bulky archive and research files on Workspace NVMe; avoid filling root overlay. Active tmux/locks remain untouched. |
| 3060 `USER-20250629DN` | `I:\Latent_Style\WEAVE` is about 181.1 GB; the full audit measured 40.87 GB free. Its existing V35 bundle contains valid P/A0/S10/K8/A3/ConvNeXt weights, V18/CNX caches, V22 and pinned HF referees. | Pool C is missing; canonical E path is 0 B though bundle E is valid. No backup payload remains on 3060 after the temporary target was removed. Workstation `G:` is not mounted on 3060; transfer must originate from the workstation. |
| Local workstation | `G:\WEAVE` occupies about 109 GB; G: has approximately 139.1 GB free and workstation I: approximately 188.1 GB free. | Backup destination is on G:. Do not confuse workstation I: with the separate 3060 I: volume. |

## Backup closure selection

The primary closure is the adopted V35 Production recipe: source identities and the 4,400-row training pool; V18 latent/structure/luma and Test750 caches; V32 Stiefel/K8/E stats; original V22 E teacher and Pool C P targets; A0/S10 and ConvNeXt/VGG frozen weights; selected V35 E/P checkpoints plus configs, source code identity, logs and full resume state where available; referees and protocol assets for later Test750 validation. Preserve any R5/P2A adaptation evidence as a separate optional closure, not as the organizing recipe. Do not merge the two new-domain teacher pools or confuse them with V22.

The larger deploy/research closure adds V35 P-Core C2, E-Core Final, A0, S10B, Pool C, V22 teacher pool, V18 test750 structure cache, shared referee weights (CSD/DINO/CLIP/ConvNeXt/VGG), and selected source data. The cache inputs are backed up even where an adaptation config did not sample them, so the destination can run V35 Production as well as the domain recipe after its missing pieces are supplied.

| Payload | Observed/planned bytes | Notes |
|---|---:|---|
| V35 training core | 4,559,765,956 B | Exact sum of E/P weights, V18 train cache, V32 train CNX/K8/E stats, V22 teacher, Pool C, A0/S10, VGG/ConvNeXt. Excludes code/config manifests and Test750. |
| Test750 protocol assets | 172,894,019 B | V18 test structure cache (172,033,574 B), tasks/references and cached reference features (860,445 B). |
| Raw V35 train/test images | 571,003,072 B | 5,000 `distinct5_512/train` files (527,527,365 B) and 150 `data/test` files (43,475,707 B). |
| Training + raw data + protocol | 5,303,663,047 B | V35 training core + protocol assets + raw images; excludes evaluator-only CSD/DINO/CLIP, code, manifests and Python environment. |
| Optional evaluator referees | At least 3,303,759,498 B | CSD 2.438 GB, DINO-small 88 MB and CLIP-B/32 605 MB; keep separate from the training backup. |
| 3060 missing/invalid | Pool C absent; E canonical path 0 B | Pool C must be copied from a verified source to make V35 P recipe complete. Restore E only inside the backup payload from the 44,586,942 B deploy E; keep the live zero-byte path as evidence. |

The workstation payload contains 5,801,832,416 B across 7,113 files and matches the local source manifest with zero mismatches. The 5,000 training images and 150 Test750 sources match 4090 files by path, bytes and SHA. Code lineage differs: 4090 run metadata records source paths but no per-file hashes; `4090_runtime_source_files.json` preserves that list, while the local payload records the workstation's current code snapshot.

The 4090 has CSD/DINO-small/CLIP under `/root/Workspace/WEAVE_VAE/eval_cache` (also exposed as `/root/Workspace/eval_cache`); ConvNeXt/VGG are under `/root/.cache/torch/hub/checkpoints/`. 3060 has pinned referees under `I:\Latent_Style\eval_cache\hf` and ConvNeXt/VGG under `I:\Latent_Style\eval_cache\torch\hub\checkpoints`. CSD/DINO/CLIP are evaluation-only; they are not included in the V35 training backup. VGG19/DINO-B/CLIP-L and partial `.part` downloads are outside the V35 training closure.

High-risk provenance anomaly: in the P2A release, `runs/v28_unified/pools/pool_V22_clean.pt` has the same SHA256 and 491,650,233-byte size as `runs/adapt_p2a/teacher_pool.pt`, while canonical V35 `WEAVE/runs/v28_unified/pools/pool_V22_clean.pt` has a different SHA256. The P2A E config names its custom teacher pool, but this release-local V22 path must be preserved as-is and excluded from V35 closure until its lineage is resolved. R5's self-distilled pool also has a separate hash. No cleanup or deduplication is authorized by this finding.

## Destinations and verification gate

- Local: `G:\WEAVE\backups\training_v35_20261209\` (current payload 5,801,832,416 B; G: had approximately 125.8 GB free after staging and ledgers).
- 3060: `I:\Latent_Style\WEAVE_TRAINING_BACKUP_20261209\` (the temporary destination was removed after a bad mapping; recreate only after the workstation-to-3060 transfer route is verified).
- 4090 source-of-truth: keep existing release/run files and the shared image roots; do not “tidy” or delete after copying.

The workstation payload is the current backup copy. 3060 transfer is deferred because the host is unstable. No V35 payload is present there; do not count the removed temporary target as a backup. If resumed later, copy from the workstation to 3060 I:, then supply Pool C from a verified canonical source and check SHA `c6bd7992…` before writing a 3060 receipt.
