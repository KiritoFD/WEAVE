# Training recipes and recovery

Updated 2026-12-10. The sole maintained Production recipe is [V35_PRODUCTION.md](V35_PRODUCTION.md). Recipe, asset identity, backup acceptance and live execution are separate records.

| Page | Purpose |
|---|---|
| [V35 Production recipe](V35_PRODUCTION.md) | Adopted E/P training objectives, budgets, assets and exact recovery boundaries. |
| [R5 and P2A adaptation recipes](ADAPTATION_R5_P2A.md) | How the two new-domain recipes inherit V35 and where data, teacher and loss settings change. |
| [Assets, downloads and rebuild](ASSETS_AND_REBUILD.md) | Which inputs are required, public download sources, local/remote source locations, and rebuild limits. |
| [Retention and cleanup record](CLEANUP_AND_RETENTION_20261209.md) | V35 identity hashes, protected assets and dated deletion receipts. |
| [Backup closure and acceptance](BACKUP_PLAN_20261209.md) | Verified workstation payload and its 2026-12-10 copy to the 3060 F: HDD, linked from I:. |

The accepted archive covers 7,119 manifest items / 10,189,586,679 B: the V35 payload plus selected R5 recovery files. This is a physical backup acceptance, not a deployment or retraining result. Live disk/service snapshots and unresolved package delivery belong in the [single progress record](../exp/WEAVE_CLEANUP_PROGRESS_20261210.md).

R5-WikiArt and P2A-256 are V35-derived scratch adaptations with distinct data/evaluator contracts; their [results](../ablation/ADAPT4090_RESULTS_20261209.md) do not replace the Production protocol.

`--check`, smoke, `TRAINED`, image generation, scoring, full Test750 acceptance and local package recovery are separate states. The resolved run request and primary metrics/evidence outrank a scaffold config or older operational snapshot. Never infer a current remote session from this index.
