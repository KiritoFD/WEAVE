# Reproduction and recovery

**Status:** current HELIOS E00+P11 reproduction entry. It separates adopted inference identities, random-init scratch recipe, cache status and evaluation status. The machine registry in [ASSET_MANIFEST.md](ASSET_MANIFEST.md) is authoritative for file presence; [V35_PRODUCTION.md](../training/V35_PRODUCTION.md) owns the training recipe.

## What can be reproduced

The adopted closed-set system uses E00 (`08ee4406…`) and P11 (`5a175f4e…`), with A0 encoding, A3 startpoint conditioning and S10B decoding. The current local tree has E00 at `runs/bundle_P00/ecore.pt`; the SHA-verified P11 is under the authorized external asset root. The final package supplies portable relative/root-token paths. The accepted local 3060 deployment bundle contains an older E/C2 release and is not the adopted E00/P11 source.

E00/P11 adopted checkpoints are for inference only. Current training starts from random initialization and does not require an adopted optimizer/RNG/sampler resume. Earlier CPU warm-start receipts are historical loader evidence and do not establish the scratch training or CUDA training status. The old R5 E resume belongs to another recipe.

## End-to-end steps

1. Read the [final recipe](../training/V35_PRODUCTION.md), [canonical asset registry](ASSET_MANIFEST.md), and [cache registry](cache_registry.json).
2. Set isolated `WEAVE_ROOT`, `WEAVE_ASSET_ROOT`, and `WEAVE_EVAL_CACHE_ROOT` paths; run `--check` on `configs/helios/e_core_scratch.json` and `p_core_scratch.json`.
3. If training is requested, use NVIDIA CUDA and isolated outputs; E and P both start from random initialization. Do not use adopted inference weights as initial parameters.
4. Run current inference with `python -m deploy.helios.infer --mode e|p --strength <frozen-point> ...`; E-only does not load P. Supported strength points and complete P11 schedule are listed in [EVALUATION.md](EVALUATION.md).
5. Build only missing current caches through [ASSETS_AND_REBUILD.md](../training/ASSETS_AND_REBUILD.md). Build into a clean target and verify source order and output schema before retiring an existing current input.
6. For full quality evaluation, follow [EVALUATION.md](EVALUATION.md), retaining exact task, weight, schedule, decoder and referee identities.

`--check`, short training smoke, inference smoke and full All750 acceptance prove different states. A successful cache sample smoke does not prove full source identity or exact reconstruction of historical outputs. Missing V20/V22 lineage affects those cache rebuild stages and does not require preserving historical model binaries or resume states.

## Evaluation and claims

The fixed task file contains 750 ordered tasks: Cross600 and Same150. Report both; the Same150 path is not bypassed. Aggregate C, DINO-S and CSD Top-1 separately using `.8×Cross600 + .2×Same150`, then compute BSS once; do not average split-level BSS. Test750 participated in development and is not an untouched holdout; separate Artist/Holdout contracts remain separately identified.

The adopted E/P hashes and paper results are in the frozen [`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md). That document is read-only during closeout. The actual submitted bytes remain unverified as `SUBMITTED_BYTES_UNVERIFIED`; this status does not block historical training-asset retirement.
