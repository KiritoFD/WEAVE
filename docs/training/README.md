# Training

**Status:** HELIOS E00+P11 is the sole current closed-set five-style training route. Historical V0–V34, old C2/P8, P00 and unselected arms are retired from active use.

- [Final recipe and trainability status](V35_PRODUCTION.md) is the only current model/optimizer contract.
- [Assets, cache registry and rebuild steps](ASSETS_AND_REBUILD.md) identify each input by role, current consumer, build source and verification level.
- [Reproduction asset manifest](../reproduction/ASSET_MANIFEST.md) records canonical final assets and bounded historical exceptions.
- [R5/P2A adaptation research](ADAPTATION_R5_P2A.md) is a distinct new-domain research contract, not a second production recipe.

Before a full run, validate an explicit request with `python train.py --config <JSON> --check`, then run the isolated warm-start smoke defined by the E/P recovery receipt. `--check`, a small training smoke and the complete Test750 quality gate establish different claims. Never treat a retired checkpoint or accepted older deployment package as an adopted E00/P11 training source.

The 2026-12-09 backup/retention pages describe the preceding V35-era policy. They are dated historical records and do not override the current closeout policy in [`cleanup.md`](../../cleanup.md) or [`PROJECT_CLOSURE.md`](../engineering/PROJECT_CLOSURE.md).
