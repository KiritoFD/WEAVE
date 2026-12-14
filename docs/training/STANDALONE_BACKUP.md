# HELIOS standalone package on L

This is the sole package/recovery guide for the final E00+P11 delivery. The package is generated from one committed repository snapshot plus verified private/fixed assets. It does not carry the full 10,545-image WikiArt tree, the old V35/R5 package, historical optimizer/resume data, `.git`, or public model weights.

## Final package contents

The package root contains `payload/`, `manifests/package_files.jsonl`, `manifests/ASSETS.json`, `README_STANDALONE.md`, `DOWNLOAD_EXTERNAL_ASSETS.py`, and `verify_package.py`.

`payload/` is the committed runnable source and documentation, frozen `icme2027/` candidate, exact random-init E/P requests, current HELIOS inference CLI and relative weight manifest, the E00/P11/A0/S10B weights, and the minimum fixed training/evaluation closure. The current packer resolves the 4,400 ordered V18 fit rows plus 300 holdout rows to their source image identities (using curated D5 files where that is the registered source and selected numeric-ID WikiArt originals otherwise), stores image bytes once by SHA-256, includes the 150 Test750 source images and the 150 current reference images as a separate mapped collection, and records the original path/row ID mapping in `payload/assets/source_image_index.json`. The full 10,545-image tree and its redundant original dump are excluded. The 150 reference feature cache is retained; 29 current reference images match their frozen JPEG SHA and 121 differ, so package metadata labels the current RGB and frozen feature identities separately.

Required exact tensor closure:

| Role | Bytes | SHA256 prefix |
|---|---:|---|
| E00 inference checkpoint | 44,596,946 | `08ee4406` |
| P11 inference checkpoint | 178,215,700 | `5a175f4e` |
| A0 encoder / S10B decoder | 136,691,814 / 42,682,134 | `70715532` / `ac0bf250` |
| V18 train/test structure caches | 1,426,688,822 / 172,033,574 | `1da54ebb` / `533cddc9` |
| E teacher targets / compact P Pool C | 491,649,830 / 39,957,731 | `d572da49` / `0dc3186c` |
| Fitted Q32/K8/raw-statistics/A3 pack | 93,538,335 | `ce2c49dc` |
| Frozen Test750 reference features / CSD prototypes | 244,917 / 24,761 | package manifest |

ConvNeXt-Tiny (114,419,221 B) and VGG16 (553,433,881 B) are public pinned downloads, not embedded weights. DINOv2-small, CLIP and CSD referees are downloaded only for full evaluation. The current size limit is 50,000,000,000 B for the archive; the actual extracted and compressed byte counts are recorded in the final closeout receipt and SHA sidecar.

## Build and verify

Build to a new empty staging directory and a temporary archive; the old L package is not overwritten during construction:

```powershell
python -m src.infra.standalone.build `
  --package-root <new-empty-staging> `
  --archive <new-archive.zip> `
  --p11 <verified-payload>/models/adopted/P11/pcore_submitted_recipe_5a175f4e.pt `
  --csd-prototype <verified-payload>/pseudo_gt_24h/csd_proto.pt `
  --source-payload-root <verified-payload>
python -m src.infra.standalone.verify <new-empty-staging>
```

The builder requires a clean committed source tree, checks the exact final model and fixed-asset sizes/SHA, verifies each row in the prior package's 4,700-image source index against the V18 cache, copies only those selected source images and the required evaluation set, writes the per-file manifest and creates a ZIP plus SHA-256 sidecar. It does not require a separate full 10,545-image corpus. Keep the L drive/volume private; the package includes no credentials or full Git history.

## Restore from an empty directory

Run from the directory containing the final ZIP. The restore subdirectory must not already exist:

```powershell
$restore = Join-Path $PWD 'restore_empty'
if (Test-Path $restore) { throw "restore directory already exists: $restore" }
Expand-Archive -LiteralPath (Join-Path $PWD 'WEAVE_HELIOS_FINAL.zip') -DestinationPath $restore
Set-Location $restore
python .\verify_package.py .
$env:WEAVE_ROOT = (Resolve-Path (Join-Path $restore 'payload')).Path
$env:WEAVE_ASSET_ROOT = $env:WEAVE_ROOT
$env:WEAVE_EVAL_CACHE_ROOT = Join-Path $restore 'external_assets\eval_cache'
$env:PYTHONDONTWRITEBYTECODE = '1'
python .\DOWNLOAD_EXTERNAL_ASSETS.py --cache-root $env:WEAVE_EVAL_CACHE_ROOT --profile runtime
Set-Location $env:WEAVE_ROOT
python train.py --config configs/helios/e_core_scratch.json --check
python train.py --config configs/helios/p_core_scratch.json --check
```

First install a CUDA-compatible PyTorch/torchvision build, then `python -m pip install -r requirements.txt`. The public runtime downloader verifies exact ConvNeXt/VGG SHA-256 values. The full-evaluation profile also installs `lpips==0.1.4` and the OpenAI CLIP package at commit `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`; it verifies the LPIPS Alex weight SHA. Full referee assets are retrieved with pinned repository revisions:

```powershell
python (Join-Path $restore 'DOWNLOAD_EXTERNAL_ASSETS.py') --cache-root $env:WEAVE_EVAL_CACHE_ROOT --profile full-evaluation
```

The two scratch checks use the package-contained V18 cache and canonical fixed condition/teacher inputs; they do not initialize from E00/P11. They validate request and asset resolution only, not a full training run.

## Inference smoke

After installing the repository's CUDA-compatible requirements and downloading runtime weights, use any RGB input image:

```powershell
$eOutput = Join-Path $restore 'package_smokes\e_only.png'
$pOutput = Join-Path $restore 'package_smokes\p11_s125.png'
python -m deploy.helios.infer --weights deploy/helios/weights.json --mode e --strength 0.30 --input data/test/Early_Renaissance/Early_Renaissance__andrea-mantegna_adoration-of-the-magi-central-panel-from-the-altarpiece.jpg --output $eOutput --target 1 --seed 20261185
python -m deploy.helios.infer --weights deploy/helios/weights.json --mode p --strength 1.25 --input data/test/Early_Renaissance/Early_Renaissance__andrea-mantegna_adoration-of-the-magi-central-panel-from-the-altarpiece.jpg --output $pOutput --target 1 --seed 20261185
```

Supported E and P strengths are the finite points in the frozen inference grid, not an interpolation guarantee. The E route loads no P model. The P route uses the matched P11 schedule, K1 mean, two-branch six-step solver and S10B `.18215`/PQC contract. An inference smoke is not a Test750 quality score.

## Replacing the prior L package

Only after the archive SHA, independent empty-directory extraction, package verifier, both scratch `--check` commands and available inference smoke pass: replace the prior `WEAVE_HELIOS_FINAL.zip` and its `.sha256` sidecar in the existing private L-drive backup directory. Keep the old archive intact until the staged replacement has passed all checks; then replace the ZIP and sidecar together and verify the installed SHA. Remove obsolete extracted V35 staging only after the final archive manifest proves every retained required input is present. Record the exact archive path, compressed/extracted bytes, SHA256, restore commands, tests and actual before/after L free space in the single [PROJECT_CLOSURE.md](../engineering/PROJECT_CLOSURE.md) closeout.

The exact E00 original resolved training request and some P11 effective-run provenance are not recoverable from current receipts. The scratch configs are explicit random-init requests; their documented unknowns remain unknown and do not block package restoration or current inference.
