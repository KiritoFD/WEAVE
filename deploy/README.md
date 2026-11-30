# CLEAVE 3060 deployment package

This directory packages the frozen V35 inference implementation for reproducible RTX 3060 deployment. Source is frozen from a specified Git commit; live, uncommitted research refactors are never included. The optimized candidate keeps the accepted V35 weights, midpoint-startup six-step solver, four CFG branches, and source protocol. Compilation, CUDA graphs, and memory layout remain selectable implementation settings and need formal parity/quality acceptance before being described as quality-preserving.

The existing committed S3 deployment evidence used `compile_mode=""`. Do not treat that run as validation of selectively compiled inference. The archive therefore says `unvalidated` unless it receives a full Test750 acceptance report whose config, frozen-source, and bundle hashes all match.

## Run the 3060 optimization queue

The persistent WSL session for the 3060 GPU can be launched with tmux. It holds a Linux-filesystem lock, waits behind other work, then runs the baseline and candidate probes serially:

```bash
cd /mnt/i/Latent_Style/WEAVE
tmux new-session -d -s cleave-deploy 'bash deploy/run_3060.sh'
tail -f runs/deploy_3060/probe.log
```

The queue records status and measurements under `runs/deploy_3060/`. It rejects an active CUDA compute process and does not start a second worker on the card.

## Freeze committed inference sources

Run from the repository root after the deploy runtime and gate code have been committed:

```powershell
python -m deploy.package --freeze --freeze-revision 5512681e9f83ca243e3bd6f646197a7dee6bc706
```

This reads Python files from Git objects, walks the static import closure of the pipeline, Test750 generator/gates and raw measurement utilities, then verifies imports in an isolated subprocess. The only intentional source patch changes frozen `src/utils/runtime.py` so `REPO` resolves from `WEAVE_ROOT`; that lets the immutable code snapshot use the installed repository's data and output directories. The patch and all frozen source hashes are recorded in `runs/deploy_3060/frozen/freeze_manifest.json`.

The inference snapshot uses the last committed source tree that still contains the compatible V35/V32 model dependency graph (`5512681e`). The deployment runner and packager are versioned separately in the release commit. Both commits are recorded in the manifests. Use `--overwrite` only when deliberately replacing a frozen snapshot. To add another required import root, repeat `--root-module package.module`; all roots must exist in the source commit.

## Assemble a reproducible release directory

First verify or build the deployment bundle using the repository's bundle tooling. Then package the chosen candidate config:

```powershell
python -m deploy.package --pack `
  --revision HEAD `
  --source-revision 5512681e9f83ca243e3bd6f646197a7dee6bc706 `
  --frozen runs/deploy_3060/frozen `
  --bundle runs/deploy_bundle_v35 `
  --config deploy/configs/compile_ps.json `
  --out runs/deploy_3060/package
```

The release contains `deploy/`, `frozen/`, `bundle/`, the exact JSON configuration, an inference requirements file, `release_manifest.json`, and `SHA256SUMS`. Bundle asset sizes and SHA-256 values are checked against `bundle/manifest.json` before assembly. The package release manifest labels a package `unvalidated` by default.

After the candidate passes the complete paired Test750 quality gate, provide a JSON acceptance record with this exact schema and the hashes from the frozen manifest, bundle manifest, and candidate config:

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

Then rerun `--pack --acceptance runs/deploy_3060/acceptance.json`. A mismatched hash, incomplete report, or non-passing status fails the packaging command. No speed probe, smoke test, or partial sample report can mark a package accepted.

## Install and run

Install a CUDA-enabled PyTorch/torchvision pair compatible with the target driver, then install the package's other pinned-range dependencies:

```bash
python -m pip install -r requirements-deploy.txt
```

Set `WEAVE_ROOT` to the repository or a data/output root containing the protocol assets expected by the frozen evaluators. Set `CLEAVE_FROZEN_ROOT` only if the frozen source directory is outside `runs/deploy_3060/frozen`. Run commands from the release root:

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

`--mode e` loads no P-Core. Target IDs are fixed by the five-style protocol: Early Renaissance 0, Impressionism 1, Minimalism 2, Rococo 3, Ukiyo-e 4. Keep the config, frozen snapshot, checkpoint bundle, protocol/data manifests, and seed together when reproducing a result. Verify a transferred archive with:

```bash
sha256sum -c SHA256SUMS
```

On Windows, use an equivalent SHA-256 verification script. Do not run concurrent GPU benchmarks beside the persistent 3060 VLM service or other workers; schedule them serially and record the exact config and asset hashes.

## Optimization configs

All candidates preserve midpoint startup, six P-Core steps, four CFG branches, FP16 inference precision, source preprocessing, and the S10 decoder. The probe compares the deployment S3 baseline against NCHW eager S10, selective S10 compilation, selective P-Core + S10 compilation, full selective compilation, and fixed-component CUDA Graph capture. Compilation/capture warm-up is excluded from steady-state samples and recorded separately. Only a candidate with end-to-end speed gain, successful layer parity, and both E/P Test750 non-inferiority gates is eligible for the final package.

## Acceptance gates

Compare each candidate with the S3 accepted baseline using fixed task IDs, source images, target IDs, noise, checkpoint hashes, output size, and S10 decoding. Before a full quality run, require layer-wise parity on a five-style stratified sample including same-style, wrong-style, zero-strength, and `tau0=0` controls. Record latent and RGB max/mean absolute error, RMSE, cosine similarity, output finite checks, NFE, peak allocated/reserved/driver memory, and warm steady-state B1/B4 latency with compile/warm-up excluded. Report both GPU-event and host RGB-to-RGB timing.

Only the complete paired Test750 source-clustered bootstrap gate can produce the acceptance report. Preserve all specified DINO-C/S, CSD Top-1, Same150, and LPIPS non-inferiority limits from the frozen gate code. Any changed solver step count, startup method, checkpoint, precision contract, preprocessing, or branch formula is a different model/config and requires its own independent gate.
