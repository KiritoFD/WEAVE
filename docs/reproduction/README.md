# Reproduction and recovery

**Status:** current HELIOS E00+P11 reproduction entry. It separates adopted model identity, verified asset location, warm-start state, cache rebuild status and evaluation status. The machine registry in [ASSET_MANIFEST.md](ASSET_MANIFEST.md) is authoritative for file presence; [V35_PRODUCTION.md](../training/V35_PRODUCTION.md) owns the training recipe.

## What can be reproduced

The adopted closed-set system uses E00 (`08ee4406…`) and P11 (`5a175f4e…`), with A0 encoding, A3 startpoint conditioning and S10B decoding. The current local tree has E00 at `runs/bundle_P00/ecore.pt` with the adopted SHA. P11's adopted SHA has been verified on the 4090; its canonical remote and local paths are being recorded by the asset receipt. The accepted local 3060 deployment bundle contains an older E/C2 release and is a historical deployment artifact, not the adopted E00/P11 source.

E00 and P11 both pass adopted-weight CPU training smokes that save and reload full resume state. CUDA smoke was not run because an unrelated ShanShui job owned the GPUs during these checks. P11's SHA-verified file is available under the configured external asset root; set both roots before checking its config. Neither final EMA alone nor the old R5 E full-state resume recovers the adopted optimizer, scheduler, RNG or sampler state. The R5 E resume belongs to another recipe. P11's final training request ran online-only without periodic resume writes.

## End-to-end steps

1. Read the [final recipe](../training/V35_PRODUCTION.md) and check its E/P recovery receipt plus [canonical asset registry](ASSET_MANIFEST.md).
2. For E, validate `configs/helios/e_core_warmstart.json`; the tracked one-step CPU smoke request is `configs/helios/e_core_cpu_smoke.json`. For P, expose the verified P11 weight and pinned training referee assets under the configured asset roots, then validate `configs/helios/p_core_warmstart.json`.
3. Run the isolated one-step CPU smokes using the tracked E/P smoke configs and `python train.py --config <JSON> --smoke-steps 1`. The P smoke uses batch 20/micro 4 so the .15 Pool C fraction yields three sampler rows; the adopted full training recipe in `p_core_warmstart.json` remains batch 64/micro 32. Confirm adopted weights load, forward/backward and optimizer update run, and the new full-state resume can be saved and reloaded. Keep output under the isolated smoke directory.
4. Run inference smoke separately for E-only and E→A3→P and inspect 1–2 outputs against the frozen schedule. This does not substitute for full All750 evaluation.
5. Build only missing current caches through the stages and commands in [ASSETS_AND_REBUILD.md](../training/ASSETS_AND_REBUILD.md). Build into a clean target and verify source order and output schema before retiring an existing current input.
6. For a full quality rerun, follow [EVALUATION.md](EVALUATION.md), retaining the exact task, weight, schedule, decoder and referee identities.

`--check`, training smoke, inference smoke and full All750 acceptance prove different states. A successful cache sample smoke does not prove full source identity or exact reconstruction of historical outputs. Missing V20/V22 lineage affects those cache rebuild stages and does not block recovery of unrelated current components.

## Evaluation and claims

The fixed task file contains 750 ordered tasks: Cross600 and Same150. Report both; the Same150 path is not bypassed. All750 composite metrics use the prescribed .8/.2 aggregation before deriving BSS. Test750 participated in development and is not an untouched holdout; separate Artist/Holdout contracts remain separately identified.

The adopted E/P hashes and paper results are in the frozen [`icme2027/ADOPTED_CKPT_AND_RECIPE.md`](../../icme2027/ADOPTED_CKPT_AND_RECIPE.md). That document is read-only during closeout. The actual submitted bytes remain unverified as `SUBMITTED_BYTES_UNVERIFIED`; this status does not block historical training-asset retirement.
