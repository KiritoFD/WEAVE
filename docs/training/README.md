# Training recipes and recovery

This directory records the adopted V35 training recipe and its adaptations to the R5-WikiArt and P2A-256 domains. Start with V35, then follow the explicit adaptation deltas and asset rebuild/backup records.

| Page | Purpose |
|---|---|
| [V35 Production recipe](V35_PRODUCTION.md) | Adopted E/P training objectives, budgets, assets and exact recovery boundaries. |
| [R5 and P2A adaptation recipes](ADAPTATION_R5_P2A.md) | How the two new-domain recipes inherit V35 and where data, teacher and loss settings change. |
| [Assets, downloads and rebuild](ASSETS_AND_REBUILD.md) | Which inputs are required, public download sources, local/remote source locations, and rebuild limits. |
| [Three-machine backup plan](BACKUP_PLAN_20261209.md) | Backup contents, target locations, capacity and verification contract for local, 4090 and 3060. |
| [Cleanup and retention inventory](CLEANUP_AND_RETENTION_20261209.md) | V35 keep/clean/review list; cleanup decisions must be recorded before backup. |

## Current measured state — 2026-12-09

- V35 Final is the parent recipe: E-Core 2,800 updates / selected fixed EMA .994 and P-Core C2 3,500 updates / selected fixed EMA .996. R5-WikiArt and P2A-256 preserve those model families, objectives and update budgets, then declare their new-domain input and supervision changes.
- R5 and P2A P/E training completed on the 4090 through the mainline `src/train` dispatcher. R5 E and P2A E consume their own new-data P self-distillation pools. The earlier P2A E `FAILED` run remains separate from `adapt_p2a_e_restart_20261209` (`TRAINED`).
- The persistent `adapt4090_main` tmux queue remains active for Test750 generation/scoring. Preserve its session, processes and shared GPU lock until the queue reports completion.
- Storage audit found 274 GB free on 4090 Workspace NVMe but only 60 GB on its 97%-full root overlay; multiple release trees link back to canonical WEAVE, so whole-release recursive copies are unsafe.
- The P2A release-local `pool_V22_clean.pt` currently hashes identically to its P2A self-distilled teacher pool, while the canonical V35 V22 teacher has a different hash. Preserve both source copies and verify provenance before using that release-local filename for any other purpose.
- A local V35 payload and file-level manifest are verified on the workstation. 3060 backup is deferred because the host is unstable; a temporary target was removed after catching an incorrect P-checkpoint-to-Pool-C path mapping. 4090's current summary CSVs and cleanup receipts are saved locally; only the two verified checkpoint groups were deleted, with all data/JSON/log/score outputs retained.

## Rules for interpreting state

`--check`, smoke, `TRAINED`, generated images, scored images and complete Test750 acceptance are separate states. A config or queue entry is not execution evidence. For every new observation, record its timestamp, release, config SHA, source/code identity, data split, checkpoint choice, device and exact task counts.

R5/P2A are V35-derived runs, not unrelated recipes: P keeps the C2 Flow Matching objective, Y16 conditioning and 3,500-update budget; E keeps the V35 E model/loss framework and 2,800-update budget. The adaptation deltas are documented in [ADAPTATION_R5_P2A.md](ADAPTATION_R5_P2A.md). Their fresh initialization, new-domain caches and P-generated teachers make the resulting checkpoints new-domain adaptations, not exact retraining of the original V35 data run.
