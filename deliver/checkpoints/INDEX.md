# Checkpoint assets

**Current HELIOS status:** adopted E00/P11 are tracked by [`docs/reproduction/ASSET_MANIFEST.md`](../../docs/reproduction/ASSET_MANIFEST.md). No V6/V6-next weight in this directory is a current HELIOS checkpoint or recommended model.

## Current retained model dependency

| Path | Role | Status |
|---|---|---|
| `runs/vae_decoder_prune/s10_p5_lowlr/decoder.pt` | Frozen S10B decoder with its trained `post_quant_conv`; 10.66M parameters | `KEEP_FINAL`; see [`README_VAE_DECODERS.md`](README_VAE_DECODERS.md) for the A0 compatibility contract. |

## Historical V6/V6-next retirement record

`MANIFEST.json` excludes 14 small legacy V6 generator/probe checkpoints from the current keep list and records them as `RETIRED_LOCAL_UNTRACKED`, preserving their byte counts and abbreviated SHA values for audit. They total 34,811,669 logical bytes, are untracked in Git and have no current HELIOS consumer. Their physical deletion was deferred because the local command was blocked and historical tools still contain static path references, so the files remain on this workstation. They are not a canonical keep asset or a cold backup. Historical evidence, measurements and conclusions remain in `deliver/docs/`, `deliver/table/`, the protocol score data and the experiment ledger.

Older `tools/v6*`, `tools/v7*`, `tools/v7r*` and `tools/vae_suite` scripts contain static references to these old filenames. They are archived research utilities, not HELIOS runtime consumers. They are excluded from the current checkpoint inventory. Their historical research can be resumed only if a retired checkpoint is intentionally restored from a separately authorized source; this closeout does not preserve one.

The E00/P11 adopted weights and their trainability closures are not indexed here because their canonical locations are in the private training/runtime asset manifest. Do not substitute the accepted 2026-11-30 V35 E/C2 deployment bundle for adopted E00/P11.
