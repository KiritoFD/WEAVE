# Storage cleanup and retention inventory

Updated 2026-12-10; filename retained for existing links. Asset hashes and 4090 deletion receipts below come from the 2026-12-09 audit, not a new full rehash. Backup destinations and acceptance are maintained in [BACKUP_PLAN_20261209.md](BACKUP_PLAN_20261209.md); dated disk/service snapshots and execution details belong in the [single progress record](../exp/WEAVE_CLEANUP_PROGRESS_20261210.md). Logical deleted bytes are not a measured increase in mount free space.

## V35 training identity to retain

The adopted V35 Final system uses the identities in the [asset manifest](../reproduction/ASSET_MANIFEST.md). The following 4090 paths, sizes and hashes were verified on 2026-12-09 and remain protected:

| Asset | 4090 path | Bytes | SHA256 | Reason |
|---|---|---:|---|---|
| E-Core selected EMA, step 2800 | `/root/Workspace/WEAVE/runs/v32_nodino/ecore/ECore_NoDINO/ECore_NoDINO_final.pt` | 44,586,942 | `9e226f6f8d1fc82f5aaf4d0f74954447008355f58b50080171fc89f4283535dc` | V35 Final selected E model, including required stats/priors |
| P-Core selected EMA, step 3500 | `/root/Workspace/WEAVE/runs/v34_frontier/stage_c/C2_44m_q32/C2_44m_q32_final.pt` | 178,204,478 | `50bcbb4fbc3daf527a0349d2e68b604914c216fae3ac9746b2a49efb3c36ad4c` | V35 Final selected 44.54M C2 model |
| V18 training cache | `/root/Workspace/WEAVE/runs/v18/cache/ccf_pool_cache.pt` | 1,426,688,822 | `1da54ebb4f084818487aebe894430808aba74766c7fb16943ed3aa0f1ad1fdd2` | 4,400 train latents/conditions and 300 holdout |
| V18 Test750 structure cache | `/root/Workspace/WEAVE/runs/v18/cache/test750_struct_cache.pt` | 172,033,574 | `533cddc93fafcddb8783f962e9f702b3345316a5cc0c57b8e6e2a2d69e898dea` | Fixed source structure inputs for 750 evaluation tasks |
| V32 ConvNeXt Stiefel cache | `/root/Workspace/WEAVE/runs/v32_nodino/cache/cnx_stiefel_cache.pt` | 1,101,876,204 | `6ff639b1a8f584fc58c765b4470ebbfa2c30a910eee4e93d502246c7cfb652da` | Q32 conditioning cache |
| V32 K8 bank | `/root/Workspace/WEAVE/runs/v32_nodino/cache/k8_cnx417_bank.pt` | 5,552,862 | `481851e86278161bc7b77de2c514646e0d9f0ca0f5184412072783de710ff43a` | P style bank |
| V32 E raw stats | `/root/Workspace/WEAVE/runs/v32_nodino/cache/ecore_raw_stats_cnx417.pt` | 9,703 | `345efe5da633e3996077b0f9caea6998c2a94a4030635d4a637d59955d5cc293` | E style statistics |
| V22 E target pool | `/root/Workspace/WEAVE/runs/v28_unified/pools/pool_V22_clean.pt` | 491,649,830 | `d572da4987763ffba68b1afcc6fb373f67e4348829ac5131b559158a2213f591` | Original production E supervision; distinct from domain self-distilled pools |
| Pool C P target pool | `/root/Workspace/WEAVE/runs/v28_unified/pools/pool_C.pt` | 463,970,065 | `c6bd799201c55eb6f14ef0b567a59a9ef7480dd1ce5171fbbe481d5fc5e783b1` | Production P target mixture |
| A0 encoder | `/root/Workspace/WEAVE/runs/a0/a0_encoder_only.pt` | 136,691,814 | `70715532435ad6c254d69c21090d08a22f33f63b242320da034bdadcbbff1eee` | Required to rebuild latent caches |
| S10 decoder | `/root/Workspace/WEAVE/deliver/checkpoints/runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | 42,682,134 | `ac0bf25007d28b2234aa6afcfeab3dd35242f5aef69f9ed49194a9a2ba83a58d` | Frozen training bridge, cache and evaluation decoder |
| ConvNeXt feature weights | `/root/.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth` | 114,419,221 | `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d` | Production feature bridge and P endpoint SWD |
| VGG16 feature weights | `/root/.cache/torch/hub/checkpoints/vgg16-397923af.pth` | 553,433,881 | `397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0` | Production feature bridge, pixel/Moments and P endpoint SWD |

Also retain the configs, trainer/import closure, source manifests/logs, P4/V35 selection evidence, evaluation task/reference manifests and environment records. Recovery copies and exact resume scope are described in the [backup acceptance record](BACKUP_PLAN_20261209.md).

## 4090 keep and cleanup decisions

| Classification | Asset / action | Evidence and boundary |
|---|---|---|
| Shared cache retained | `/root/.cache/torch/inductor` (1,572,946,753 B observed); `/root/Workspace/.inductor_cache` (173,454,912 B observed) | Rebuildable but shared by active services; no reason to incur recompilation. Historical size observations only. |
| Frozen | R5 and P2A release `pool_C.pt` copies, 463,970,065 B each | Preserve their evaluation/recovery roles; matching canonical SHA does not prove hardlink identity or authorize deduplication. |
| Preserve distinct lineage | P2A release `pool_V22_clean.pt`, 491,650,233 B; SHA `5030b680…` | Matches P2A teacher pool, not canonical V35 V22 (491,649,830 B; SHA `d572da49…`). Never merge by filename. |
| Protected runs/assets | `runs/v35_final`, all R5/P2A stages, ShanShui, active/frozen runs, production parents and shared dependencies | Retain data, JSON, logs, metrics, raw/evaluation evidence and selected weights. `.pt/.bin` extension does not identify a model checkpoint; `v35_final/raw` includes result tensors. |
| Removed 2026-12-09 | `/root/.cache/torch/hub/checkpoints/VGG16_class_10400.pth.part`, 707,488,473 B | Stale incomplete download, zero exact open descriptors at removal; SHA `76afeab691c55e79d8049da6f32338becd34669f3362a530d282061619003283`. Required VGG16 weights are separate. Path rechecked absent. |
| Removed with receipt | R5 seed42 all-SWD-off, 14 redundant same-step `resume.pt` files | 13,986,596,508 B. Compared P `model/ema` and E `model/disc`; optimizer/RNG and E `ema_shadows` were not compared. Retained final resumes, standalone EMA/online, configs, metrics, images, status and logs. Exact receipt: [R5](../exp/WEAVE_CHECKPOINT_CLEANUP_R5_RECEIPT_20261209.json). |
| Removed with receipt | R4.1 P arms, 20 step-200/400 periodic resumes | 16,039,159,280 B. Same-run final resumes at step500/600 retained model/EMA/optimizer/RNG; all final/online/tail-SWA, JSON, logs and 4×750 evals per arm retained. R4 remains `PARTIAL_BLOCKED`. Exact receipt: [R4](../exp/WEAVE_CHECKPOINT_CLEANUP_R4_RECEIPT_20261209.json). |

The 4090 runs cleanup also removed 10 completed R5 terminal resumes (9,599,044,646 B) and 31 exact duplicate R6.1 smoke step-zero initializers (2,791,261,624 B). Cumulative historical deletion: 75 files / 42,416,062,058 B logical. For removed R5 arms, EMA/online and experiment records remain but optimizer/RNG resumes do not; exact continuation requires retraining. Retained R5/P2A trees are now frozen. The R6.1 formal P111 resume remains protected because its status was unresolved.

Do not purge `/tmp`, shared HuggingFace/Torch caches, other projects or system paths from historical size estimates. Further cleanup is limited to individually evidenced, non-frozen WEAVE candidates after exact path, mount, identity, consumers, open handles and activity checks; deletion belongs to the root executor and requires a receipt. The 3060 cleanup acceptance—37 source-paired root `.pyc` files / 849,592 B removed, two unmatched `.pyc` retained—is recorded in the [single progress record](../exp/WEAVE_CLEANUP_PROGRESS_20261210.md). No broader machine purge is implied.
