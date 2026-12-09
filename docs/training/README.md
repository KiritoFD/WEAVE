# Training recipes and recovery

The sole maintained Production recipe is [V35_PRODUCTION.md](V35_PRODUCTION.md). This index links the separately scoped adaptation, asset and dated delivery records; it does not mirror changing machine status.

| Page | Purpose |
|---|---|
| [V35 Production recipe](V35_PRODUCTION.md) | Adopted E/P training objectives, budgets, assets and exact recovery boundaries. |
| [R5 and P2A adaptation recipes](ADAPTATION_R5_P2A.md) | How the two new-domain recipes inherit V35 and where data, teacher and loss settings change. |
| [Assets, downloads and rebuild](ASSETS_AND_REBUILD.md) | Which inputs are required, public download sources, local/remote source locations, and rebuild limits. |
| [Backup and cleanup record](CLEANUP_AND_RETENTION_20261209.md) | Dated keep/delete decisions and execution receipts; not a current free-space report. |
| [Historical backup plan](BACKUP_PLAN_20261209.md) | V35 workstation payload closure and deferred 3060 copy; use as a dated record. |

Current new-domain results, storage and package status are in the [dated 4090 result report](../ablation/ADAPT4090_RESULTS_20261209.md) and [storage/delivery progress report](../exp/WEAVE_CLEANUP_PROGRESS_20261210.md). This page separates current review from the dated 2026-12-09 historical snapshot; never treat the dated mount, tmux or transfer values as live state. R5-WikiArt and P2A-256 are V35-derived scratch adaptations, not exact Production reruns; see [their distinct protocol and data lineage](ADAPTATION_R5_P2A.md).

`--check`, smoke, `TRAINED`, image generation, scoring, full Test750 acceptance and local package recovery are separate states. The resolved run request and primary metrics/evidence outrank a scaffold config or older operational snapshot. Never infer a current remote session from this index.
