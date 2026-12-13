# Training

**Status:** HELIOS E00+P11 is the sole current closed-set five-style training route. Historical V0–V34, old C2/P8, P00 and unselected arms are retired from active use.

- [Final recipe and trainability status](V35_PRODUCTION.md) is the only current random-initialization model/optimizer contract.
- [Assets, cache registry and rebuild steps](ASSETS_AND_REBUILD.md) identify each input by role, current consumer, build source and verification level.
- [Reproduction asset manifest](../reproduction/ASSET_MANIFEST.md) records canonical final assets and bounded historical exceptions.
- [R5/P2A adaptation research](ADAPTATION_R5_P2A.md) is a distinct new-domain research contract, not a second production recipe.

Before a full run, validate the E/P scratch requests with `python train.py --config <JSON> --check`; both initialize randomly and use isolated output identities for any CUDA training. `--check`, a short training smoke and the complete Test750 quality gate establish different claims. Historical warm-start/resume receipts are not delivery requirements, and adopted inference weights are not scratch initializations.

The 2026-12-09 backup/retention pages describe the preceding V35-era policy. They are dated historical records and do not override the current closeout policy in [`cleanup.md`](../../cleanup.md) or [`PROJECT_CLOSURE.md`](../engineering/PROJECT_CLOSURE.md).
