# Storage cleanup and retention inventory — 2026-12-09

This is the required review list before the V35 backup. It separates assets to retain, candidates safe to clean, and files that need provenance/consumer review. Do not infer that a large folder is disposable from its size. All remote checks below are read-only unless the item is explicitly marked **CLEAN NOW**.

## V35 training identity to retain

The adopted V35 Final system uses the paired assets recorded in the repository's [asset manifest](../reproduction/ASSET_MANIFEST.md). On 4090 both selected files were present and matched those hashes:

| Asset | 4090 path | Bytes | SHA256 | Reason |
|---|---|---:|---|---|
| E-Core selected EMA, step 2800 | `/root/Workspace/WEAVE/runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` | 44,586,942 | `9e226f6f8d1fc82f5aaf4d0f74954447008355f58b50080171fc89f4283535dc` | V35 Final selected E model, including required stats/priors |
| P-Core selected EMA, step 3500 | `/root/Workspace/WEAVE/runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` | 178,204,478 | `50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c` | V35 Final selected 44.54M C2 model |
| V18 training cache | `/root/Workspace/WEAVE/runs/v18/cache/ccf_pool_cache.pt` | 1,426,688,822 | `1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2` | 4,400 train latents/conditions and 300 holdout |
| V18 Test750 structure cache | `/root/Workspace/WEAVE/runs/v18/cache/test750_struct_cache.pt` | 172,033,574 | `533cddc93fafcddb8783f962e9f702b3345316a5cc0c57b8e6e2a2d69e898dea` | Fixed source structure inputs for 750 evaluation tasks |
| V32 ConvNeXt Stiefel cache | `/root/Workspace/WEAVE/runs/v32_nodino/cache/cnx_stiefel_cache.pt` | 1,101,876,204 | `6ff639b1a8f584fc58c765b4470ebbfa2c30a910eee4e93d502246c7cfb652da` | Q32 conditioning cache |
| V32 K8 bank | `/root/Workspace/WEAVE/runs/v32_nodino/cache/k8_cnx417_bank.pt` | 5,552,862 | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` | P style bank |
| V32 E raw stats | `/root/Workspace/WEAVE/runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt` | 9,703 | `345efe5da633e3996077b0f9caea6998c2a94a4030635d4a637d59955d5cc293` | E style statistics |
| V22 E target pool | `/root/Workspace/WEAVE/runs/v28_unified/pools/pool_V22_clean.pt` | 491,649,830 | `d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591` | Original production E supervision; do not confuse with domain self-distilled pools |
| Pool C P target pool | `/root/Workspace/WEAVE/runs/v28_unified/pools/pool_C.pt` | 463,970,065 | `c6bd799201c55eb6f14ef0b567a59a9ef7480dd1ce5171fbbe481d5fc5e783b1` | Production P target mixture |
| A0 encoder | `/root/Workspace/WEAVE/runs/a0/a0_encoder_only.pt` | 136,691,814 | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee` | Required to rebuild latent caches |
| S10 decoder | `/root/Workspace/WEAVE/deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | 42,682,134 | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d` | Frozen training bridge, cache and evaluation decoder |
| ConvNeXt feature weights | `/root/.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth` | 114,419,221 | `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` | Production feature bridge and P endpoint SWD |
| VGG16 feature weights | `/root/.cache/torch/hub/checkpoints/vgg16-397923af.pth` | 553,433,881 | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` | Production feature bridge, pixel/Moments and P endpoint SWD |

Also retain the current V35 configs, exact trainer/import closure, source manifests and logs, P4/V35 evidence selecting the production identity, evaluation task/reference manifests, and complete environment/dependency record. A new backup manifest must capture the actual destination mapping and validate source bytes/SHA before copying.

## 4090 cleanup decisions

| Classification | Path / size | Decision | Evidence and reason |
|---|---|---|---|
| **CLEAN NOW** | `/root/.cache/torch/hub/checkpoints/VGG16_class_10400.pth.part` — 707,488,473 B | Remove as stale incomplete download | Mtime 2026-10-29; zero exact open file descriptors; distinct from required frozen `vgg16-397923af.pth` (553,433,881 B). It is a partial classifier download and can be downloaded again if a separate project needs it. |
| KEEP | `/root/.cache/torch/inductor` — 1,572,946,753 B actual | Retain | Generated kernels are rebuildable, but these caches are shared by services and a clean can trigger expensive recompilation. No verified reason to purge while resident services remain. |
| KEEP | `/root/Workspace/.inductor_cache` — 173,454,912 B actual | Retain | Shared compile cache; preserve to avoid service recompilation. |
| REVIEW AFTER ACTIVE QUEUE | `WEAVE_ADAPT_R5/runs/v28_unified/pools/pool_C.pt` and P2A equivalent — 463,970,065 B each | Keep until evaluation/retrieval queue closes; then verify consumers before deduplicating | Exact canonical SHA `c6bd7992…`; P adaptation P configs used fraction zero, but release folders also support evaluation and recovery. The hardlinks/identity are not implied by matching hashes. |
| REVIEW LINEAGE, PRESERVE | `WEAVE_ADAPT_P2A/runs/v28_unified/pools/pool_V22_clean.pt` — 491,650,233 B | Keep in place; exclude from production V35 closure | Exact match to P2A `teacher_pool.pt` SHA `5030b680…`; canonical V35 V22 is 491,649,830 B, SHA `d572da49…`. This is a misleadingly named copy with a different lineage. |
| KEEP FOR RESEARCH EVIDENCE | `/root/Workspace/WEAVE/runs/v35_final` — 151 GB; `runs/r5_scratch_search` — 40 GB; `runs/r4_recipe_tuning` — 32 GB; `/root/Workspace/WEAVE/backups` — 9.6 GB | Retain pending per-run dependency/metric audit | These trees contain checkpoints, resumes, reports, ablations and raw artifacts. Folder size alone does not distinguish accepted, failed, incomplete or uniquely recoverable runs. |
| REVIEW LATER | `/tmp` — 27 GB; `/root/.cache/huggingface` — 3.1 GB; extra VGG19/DINO-B/CLIP-L and model `.part` files | Preserve until project ownership and consumers are mapped | `/tmp` contains old research artifacts and archives with unclear provenance. HF and Torch caches include models beyond the V35 referee set; no blanket cache pruning. |
| KEEP | `runs/v35_final/p4/P4_R0_stiefel_seed2_final.pt` and `P4_R1_whiten_seed2_final.pt` | Preserve both; do not choose by filename or delete as duplicate | They are V35-generation training/evidence arms, but the adopted production P identity is separately recorded as `C2_44m_q32_final.pt`; preserve lineage and report evidence. |

## 3060 retention and cleanup boundaries

3060's `I:\Latent_Style\WEAVE` is about 181.1 GB with 40.87 GB free. It contains a complete, checksum-matching E/P inference bundle and most V35 training inputs, but Pool C is missing and the canonical E path is zero bytes. Restore the E file only from a hash-verified bundle; add Pool C from a verified source before claiming V35 P can train. The pinned CSD/DINO/CLIP referees exist under `I:\Latent_Style\eval_cache`. Duplicate exact files under `deploy_3060/isolated_release_test` may be removable only after a directory-level consumer/provenance audit. Keep zero-byte paths as evidence until the replacement is verified. Resolve junctions, verify open handles and identify unique runs/results before any further 3060 cleanup. No machine-wide cache purge or recursive run-directory deletion is approved by this inventory.

## Workspace scale and copy implications

| Machine/storage | Observed usage | Consequence |
|---|---|---|
| 4090 `/root/Workspace` NVMe | 3.5 TB total, 3.0 TB used, 274 GB free | Safe area for a selected archive if destination and source manifest are recorded |
| 4090 root overlay | 1.8 TB total, 1.6 TB used, 60 GB free, 97% used | Do not stage large archives or copy training caches here |
| 4090 canonical WEAVE | 349 GB total; 332 GB under `runs` | Retain history, select assets by manifest rather than copying or deleting `runs/v35_final` wholesale |
| 4090 adaptation releases | R5 13 GB, P2A 9.6 GB | Their dataset/deliver/data/runs subtrees contain symlinks into canonical WEAVE; do not dereference entire trees into a backup |
| Workstation | G: approximately 139.1 GB free; I: approximately 188.1 GB free in this snapshot | Either can hold a selected V35 closure; exact write target is stated in backup manifest |
| 3060 | I: approximately 38.1 GB free in latest agent snapshot | Selected V35 closure should fit; combined research, raw dataset and full referee copies need exact size calculation first |

## Execution ledger

| Timestamp | Action | Result |
|---|---|---|
| 2026-12-09 | Read-only inventory and classification | Complete for 4090 V35 core assets; 3060 full storage audit pending |
| 2026-12-09 | Removed `/root/.cache/torch/hub/checkpoints/VGG16_class_10400.pth.part` | Complete; 707,488,473 B, SHA256 `76afeab691c55e79d8049da6f32338becd34669f3362a530d282061619003283`; zero open descriptors at removal. Rechecked path absent. The remote documentation mirror path was not present, so the receipt is recorded here locally. |
| Pending | Generate source/target SHA256 manifest, then copy selected closure | Not yet run |
