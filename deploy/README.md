# CLEAVE 3060 deployment package

> **Historical V35/C2 release instructions.** This frozen package is not the adopted HELIOS E00/P11 runtime. Current single-image inference and its strength contract are documented in [`docs/reproduction/EVALUATION.md`](../docs/reproduction/EVALUATION.md) and implemented under `deploy/helios/`.

This directory packages the frozen V35 inference implementation for reproducible RTX 3060 deployment. Source files are read from specified Git commits; live, uncommitted research changes are never copied. The compile_ps candidate keeps the accepted V35 weights, midpoint-startup six-step solver, four CFG branches, FP16 execution, and source protocol. Only fixed-shape P-Core/S10 compilation changes the execution path.

The accepted S3 speed run used `compile_mode=""`; the new full Test750 evidence separately validates selectively compiled inference. A release is labeled `accepted` only when both E and P full-750 arms, their source contracts, fresh-generation receipts, frozen files, checkpoint bundle, config, and target environment all match their recorded hashes.

## Run the 3060 optimization queue

The persistent WSL session for the 3060 GPU can be launched with tmux. It holds a Linux-filesystem lock and serializes the baseline and candidate probes:

```bash
export WEAVE_ROOT="$(git rev-parse --show-toplevel)"
cd "$WEAVE_ROOT"
tmux new-session -d -s cleave-deploy 'bash deploy/run_3060.sh'
tail -f runs/deploy_3060/probe.log
```

The queue records status and measurements under `runs/deploy_3060/`. It rejects an active CUDA compute process and does not start a second worker on the card.

## Freeze committed inference sources

Run from the repository root after the deploy runtime and gate code have been committed:

```powershell
python -m deploy.package --freeze --freeze-revision 5512681e9f83ca243e3bd6f646197a7dee6bc706
```

This reads Python files from Git objects, walks the static import closure of the pipeline, Test750 generator/gates and raw measurement utilities, then verifies imports in an isolated subprocess. The intentional frozen source patches are explicit in `freeze_manifest.json`: `src/utils/runtime.py` resolves the project root from `WEAVE_ROOT`; `src/eval/measure.py` resolves the task protocol and outputs from `WEAVE_ROOT`; `src/utils/features.py` resolves the reference-feature cache from `WEAVE_ROOT`. Model, solver, preprocessing and optimization files stay byte-identical to their source Git blobs. The manifest stores every final frozen file hash, and packaging verifies the full tree before and after copying. A legacy manifest may contain a stale `run_isolated_python` patch annotation; it does not correspond to a source change and must not be treated as a code patch.

The inference snapshot uses the last committed source tree that still contains the compatible V35/V32 model dependency graph (`5512681e`). The deployment runner and packager are versioned separately in the release commit. Both commits are recorded in the manifests. Use `--overwrite` only when deliberately replacing a frozen snapshot. To add another required import root, repeat `--root-module package.module`; all roots must exist in the source commit.

## Assemble a reproducible release directory

First verify or build the deployment bundle using the repository's bundle tooling. Then package the chosen candidate config:

```powershell
python -m deploy.package --pack `
  --revision HEAD `
  --source-revision 5512681e9f83ca243e3bd6f646197a7dee6bc706 `
  --frozen runs/deploy_3060/frozen `
  --bundle runs/deploy_3060/bundle `
  --config deploy/configs/compile_ps.json `
  --environment runs/deploy_3060/environment.json `
  --probe runs/deploy_3060/final_speed/probe.json `
  --acceptance runs/deploy_3060/final_v2/acceptance.json `
  --out runs/deploy_3060/package
```

`--revision` selects the committed deployment CLI/runtime/config/docs and `--source-revision` selects the committed V35 inference source tree. The release contains `deploy/`, `frozen/`, `bundle/`, `config.json`, the matching `deploy/configs/compile_ps.json`, `evidence/acceptance.json`, both arm `meta.json`/`eval.json` files, fresh-generation provenance, target `environment.json`, exact-version requirements, `release_manifest.json`, and `SHA256SUMS`. It checks bundle asset hashes, every frozen-source hash, both run-start/run-end source contracts, and each arm's full task order and metadata before setting `accepted`. If no valid acceptance report is supplied, it packages as `unvalidated`.

The acceptance report must include identical `source_contract.start` and `.end` plus `generation_provenance` for both arms. Each fresh arm receipt names hashes of raw `meta.json`, measured `eval.json`, generation contract and canonical task IDs, with `n_tasks: 750` and `reused: false`. The packager recomputes the receipt hashes from `raw/` and `measured/` beside the supplied acceptance report. A missing artifact, incomplete task set, changed frozen file, or source mismatch rejects accepted packaging.

The accepted `final_v2` runner did not write a structured `generation_contract`: its receipt correctly hashes JSON `null`. That legacy receipt is accepted explicitly through preserved raw/eval hashes, matching deployment provenance, exact canonical task IDs, raw mode/knob/profile, and the as-executed runner/runtime evidence. The package records a clear `legacy_contract_note`; it does not invent a contract or alter the run artifacts. Both `runner_as_executed.py` and `runtime_as_executed.py` are included with SHA-256 values, and the packaged runtime's inference functions must match the executed runtime AST.

The release environment file captures the actual target Python/platform/device/driver/CUDA and package versions. Accepted packaging pins these installed versions exactly; CUDA-enabled PyTorch and torchvision should be installed from the matching PyTorch wheel index first.

```json
{
  "schema": "cleave_deploy_3060_acceptance_v1",
  "status": "passed",
  "full_test750": true,
  "candidate_config_sha256": "...",
  "frozen_manifest_sha256": "...",
  "bundle_manifest_sha256": "..."
}
```

Then rerun `--pack --acceptance runs/deploy_3060/final_v2/acceptance.json`. A mismatched hash, incomplete report, or non-passing status fails the packaging command. No speed probe, smoke test, or partial sample report can mark a package accepted.

## Install and run

Use Python 3.10 on Linux/WSL2, with a CUDA 12.8 compatible NVIDIA driver. Install the measured CUDA-enabled PyTorch/torchvision pair first, then the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-deploy.txt
```

The target runtime reports `torch.__version__=2.10.0+cu128`; installed distribution metadata reports `torch==2.10.0` and `torchvision==0.25.0`. Triton is 3.6.0. The installed Transformers development build is pinned to official Git commit `6034e90c7d1b591e1404596bf1d9617b529a1550` in the requirements, rather than an unavailable development version on PyPI. The release's `evidence/environment.json` records the versions and origin. This installation needs network access; model inference uses the eight bundled local weight files and needs no model download.

Run commands from the release root. The runtime automatically selects the adjacent `frozen/` snapshot. Set `WEAVE_ROOT` only if the repository/data assets are stored somewhere else; set `CLEAVE_FROZEN_ROOT` only if you deliberately store frozen sources elsewhere.

```bash
python -m deploy.infer \
  --bundle bundle \
  --config config.json \
  --input input.png \
  --output output.png \
  --mode p \
  --strength 0.72 \
  --target 1 \
  --seed 42
```

`--mode e` loads no P-Core. Default strengths are the accepted E=.75 and P=.72 settings. Target IDs are fixed by the five-style protocol: Early Renaissance 0, Impressionism 1, Minimalism 2, Rococo 3, Ukiyo-e 4. Keep the config, frozen snapshot, checkpoint bundle, protocol/data manifests, and seed together when reproducing a result. Verify a transferred archive on either Windows or Linux with:

```bash
python -m deploy.verify
```

The first request compiles the fixed shapes; keep the Python process alive to obtain the measured steady-state speed. The single-image CLI is a correctness example and pays initialization/compilation on each process launch. B1/B4 are the optimized shapes; other batch sizes use eager components. The package excludes platform-specific compiler caches, the Python/CUDA installation, source datasets and referee weights. Single-image inference needs only this package and the input image. Re-running Test750 requires the separately maintained original datasets, S3 baseline outputs and referee assets. Do not run concurrent GPU benchmarks beside other workers.

## Measured 3060 result (2026-12-01)

The final `final_v2` run completed both 750-task E/P arms and passed all five metric gates with an unchanged source/bundle contract. The separate `final_speed` probe below uses that identical frozen-source and bundle contract. Each setting has eight warm-up calls and thirty steady-state samples. The source-mismatched initial run remains historical and is excluded from release acceptance.

| Path | Batch | S3 baseline wall P50 / P95 (ms/img) | Candidate wall P50 / P95 (ms/img) | Speedup |
|---|---:|---:|---:|---:|
| E-only | 1 | 169.72 / 170.66 | 112.44 / 116.98 | 1.51x |
| E-only | 4 | 160.95 / 161.50 | 108.44 / 109.10 | 1.48x |
| E→P | 1 | 357.08 / 360.67 | 227.83 / 229.09 | 1.57x |
| E→P | 4 | 327.15 / 327.75 | 211.82 / 213.01 | 1.54x |

Initial-run paired deltas are retained in `runs/deploy_3060/acceptance.json` as historical diagnostics only. The final release embeds its own validated `evidence/acceptance.json` and exact raw metadata and measured evaluation JSON for both arms.

Evidence and hash-bound acceptance record are under `runs/deploy_3060/`. The package release records both inference and deployment source revisions. Its release manifest is `runs/deploy_3060/package/release_manifest.json`.

## Optimization configs

All configs preserve midpoint startup, six P-Core steps, four CFG branches, FP16 inference precision, source preprocessing, and the S10 decoder. The completed comparison covers the S3 baseline, NCHW eager, S10-only compilation and P-Core+S10 compilation. Full compilation and CUDA Graph configs are available experiments without release acceptance. Compilation warm-up is excluded from steady-state samples; cold compile time is not measured by this speed table. Only `compile_ps` with the two tested E/P settings is accepted.

For a repeatable component profile on the exact accepted release, first ensure the 3060 is idle, then run from the release/repository environment with its bundle, frozen sources and pinned dependencies:

```bash
export WEAVE_ROOT="$(git rev-parse --show-toplevel)"
cd "$WEAVE_ROOT"
export CLEAVE_FROZEN_ROOT="$WEAVE_ROOT/runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/frozen"
python -m deploy.profile \
  --bundle runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/bundle \
  --config runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/config.json \
  --out runs/deploy_3060/components/profile_repeat.json \
  --warmup 8 --repeats 12
```

The shown command mirrors the accepted `profile_final` source and configuration contract, using the isolated release's actual frozen tree, the accepted bundle/configuration, eight warm-up calls and twelve measured calls. The profiler checks the GPU lock and bundle/frozen/config/runtime SHA values, uses fixed real Cross tasks and CUDA events, and writes a `.partial.json` after each setting. For a new profile, the CLI defaults to 8 warm-ups and 20 measured calls. Report `host_uninstrumented`, `host_instrumented` and `stream_instrumented` separately; compute stage shares only from event time. Stage shares diagnose where time goes and are not additive host-wall accounting.

## Isolated simplification trials

The fixed-checkpoint 4/6-step and training-bank comparisons live under `deploy/trials/`; they do not change the accepted package or production configuration. The completed five-arm results are summarized in [`docs/system/optimization/3060_SIMPLIFICATION_RESULTS.md`](../docs/system/optimization/3060_SIMPLIFICATION_RESULTS.md) and full evidence is [`docs/performance/data/3060_simplifications.json`](../docs/performance/data/3060_simplifications.json). The resumable Test750 queue and its immutable generation contracts are described in `deploy/trials/matrix.json`. Launch it only on an idle 3060, with the accepted package bundle and the queue lock enabled:

```bash
export WEAVE_ROOT="$(git rev-parse --show-toplevel)"
cd "$WEAVE_ROOT"
export CLEAVE_FROZEN_ROOT="$WEAVE_ROOT/runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/frozen"
tmux new-session -d -s cleave-deploy-simplifications \
  'python3 -u -m deploy.trials.run --stage queue --bundle runs/deploy_3060/isolated_release_test/cleave_3060_compile_ps/bundle'
```

The separate E-Core SWD loss ablation uses [`deploy/training/`](training/README.md), an immutable dependency snapshot, shared initialization/RNG and a two-arm GPU-serialized queue. It is a quality ablation: the SWD tensors remain computed when their loss weights are zero, so it does not claim a training speed gain. Checkpoint generation, same-path RGB Test750 evaluation and bootstrap reporting happen in that queue; follow its `status.json` before resuming.

Results are written below `runs/deploy_3060/simplifications_v1/`. A changed solver or reconstructed bank is a separate candidate, and only its complete Test750 quality gate can establish non-inferiority. The K8-to-K4 and core-filter comparisons describe compatibility with the frozen checkpoint; they do not prove that future K8 bank training can be removed.

## Acceptance gates

Compare each candidate with the S3 accepted baseline using fixed task IDs, source images, target IDs, noise, checkpoint hashes, output size, and S10 decoding. Before a full quality run, require layer-wise parity on a five-style stratified sample including same-style, wrong-style, zero-strength, and `tau0=0` controls. Record latent and RGB max/mean absolute error, RMSE, cosine similarity, output finite checks, NFE, peak allocated/reserved/driver memory, and warm steady-state B1/B4 latency with compile/warm-up excluded. Report both GPU-event and host RGB-to-RGB timing.

Only the complete paired Test750 source-clustered bootstrap gate can produce the acceptance report. Preserve all specified DINO-C/S, CSD Top-1, Same150, and LPIPS non-inferiority limits from the frozen gate code. Any changed solver step count, startup method, checkpoint, precision contract, preprocessing, or branch formula is a different model/config and requires its own independent gate.
