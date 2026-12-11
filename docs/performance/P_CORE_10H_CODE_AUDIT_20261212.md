# P-Core 2B-Aligned 10-Hour Plan: Code Audit

Audit date: 2026-12-12. This records the source and runtime evidence checked for P11/P12/P13. It is not a quality result.

## Frozen P00 evidence

The prior production control is the remote 4090 run `P00_b64_frozen`, not the older local `r5_matrix.json` P00 definition. Its remote request and runtime evidence were read from `runs/tuning_24h_seed42/P00_b64_frozen/config/effective.json`, the stored step0 checkpoint, and the collected `rng_trace.jsonl` extract at `docs/performance/data/internal_stop_20261212/log_inputs/remote_training_inputs.json`.

- P00 used 44.54M parameters, 3,500 updates, effective batch 64 / microbatch 32, AdamW LR 3e-4, seed 42, Pool C 15%, BF16, paired RNG, A0, and S10 SWD **enabled** (`disable_s10_swd=false`). Its 400-update traces through 3,500 report SWD execution. P00 took 26.76 minutes, reached 18.78 GiB peak allocation, and ran about 0.459 seconds/update.
- The source note in the 10-hour plan said “75% instance + 25% K8” and `drop_content=0.30`; this is borne out by source. No evidence supports changing P00 into an SWD-off control.
- The shared initialization is `runs/tuning_24h_seed42/init/P_seed42/P_step0.pt`. It includes exact source manifest and asset-path provenance. Keep that file and strict provenance comparison unchanged.

## Sampling implementation and confounds

The current route is `src/train/config.py` -> `src/train/train.py::trainer_call` -> `src/train/core/recipes/p_core.py::train_pcore_v35` -> `src/train/core/p_core.py::_train_pcore_v34_impl`.

- Before the aligned-condition controls, the R5 wrapper accepted only its existing optimizer/data keys, hardcoded `style_mode="k8"`, and P-Core sampled instance style with probability .75, otherwise choosing one of eight `sub_raw417` prototypes uniformly. Content drop was hardcoded at .30.
- The new `drop_content_prob`, `style_instance_prob`, and `style_bank_mode` fields now pass the dataclass/schema, public training entrypoint, strict R5 recipe whitelist, and implementation. The full numeric controls and `style_bank_mode` are included in the training recipe and resume identity. Defaults remain .30/.75/`k8`, and the K8 branch retains its original random draw and ordering.
- `style_bank_mode="k1"` means exactly `sub_raw417.float().mean(dim=1)`, the mean of the existing eight raw 417-D class centers, used as the non-instance style input. It is not a new k-means K=1 fit or a mean of training-image instance features.
- `drop_content` also gates the Y16 auxiliary mask (`~dc`) and the optional A3 bridge mask. Thus higher drop rates reduce Y16-active examples. A3 bridge construction is only loaded when `analytic_mode != "A0"`; the public R5 wrapper fixes A0, so P11/P12/P13 receive no bridge samples. The requested P00 family therefore isolates the planned content/style sampling factors while preserving SWD-on, Y16, optimizer, model size, Pool C, seed, RNG and schedule.

## Runtime provenance failures and resolution

The remote snapshot under `/root/Workspace/WEAVE/exp/WEAVE_4090_24H_20261210/code` has no `.git` directory; its files are not directly committable. The initial remote P11 names are retained as failed audit attempts. `P11_dc65_k8_20261212c` reached the model build then failed the intentional shared-step0 provenance check at `p_core.py:524`.

The mismatch was only the path strings for ConvNeXt and VGG, not their contents. P00 step0 recorded `.../code/eval_cache/...`; the current environment resolved `@weights/...` to sibling `.../WEAVE_4090_24H_20261210/eval_cache/...`. The two file pairs have identical SHA-256 values, but source provenance binds paths as well as assets, so the strict comparison correctly failed. Do not bypass that check. The fix is to launch under the same `WEAVE_EVAL_CACHE_ROOT=<code-root>/eval_cache` setting used when P00's shared step0 was created; verify a fresh `--check` request provenance equals the step0 provenance before each new run. The later P11 run is the one to inspect for its exact launch environment.

As of the last remote check, PID 3659676 was actively running P11, at step 2100/3500, 0.440 s/update, 19.29 GiB peak allocated, with GPU utilization 93%, 23.09 GiB memory use and 371 W. The log identifies the arm as `P11_dc65_k8_20261212d`. This is runtime status only; no finished evaluation is available in this audit.

## Validation performed

- `python -m pytest -q tests/test_r5_json.py`: 22 passed.
- `python -m compileall -q src/train/config.py src/train/train.py src/train/core/recipes/p_core.py src/train/core/p_core.py`: passed.
- All three local P11/P12/P13 JSON requests parsed through `TrainingRequest`, and their style/drop settings were present in `_recipe` output. No GPU run was started from the local checkout.

The implementation and configs were committed separately as `3656db96` (controls and schema) and `46f7f2a1` (asset pointer convention). The remote training snapshot still needs the matching source changes copied under its existing owner-controlled workflow; this audit did not overwrite that live code tree.
