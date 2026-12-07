$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = 'I:\Latent_Style\WEAVE_ABLATION_20261207'
$release = 'I:\Latent_Style\WEAVE_ABLATION_EVAL_20261207'
$state = 'E:\WEAVE_ABLATION\maintenance'
$python = 'C:\Program Files\Python312\python.exe'
& $python "$state\prepare_trained.py" stage --base $base --release $release --payload "$state\trained_payload.zip" --checkpoint-tar "$state\ablation_e_b1_seed42_20261207T2100.tar.gz"
if ($LASTEXITCODE -ne 0) { throw 'Frozen release staging failed' }
foreach ($name in @('data','runs\deploy_bundle_v35','runs\v32_nodino\cache','runs\v6_r2\cache','eval_protocol\cache')) {
    $target = Join-Path $base $name
    $link = Join-Path $release $name
    if (!(Test-Path -LiteralPath $link)) {
        New-Item -ItemType Directory -Path (Split-Path $link -Parent) -Force | Out-Null
        New-Item -ItemType Junction -Path $link -Target $target | Out-Null
    }
    $item = Get-Item -LiteralPath $link
    if ($item.LinkType -ne 'Junction' -or $item.Target.Count -ne 1 -or $item.Target[0] -ne $target) {
        throw "Asset junction identity mismatch $link"
    }
}
$env:WEAVE_ROOT = $release
$env:PYTHONPATH = $release
$env:WEAVE_ASSET_ROOT = 'I:\Latent_Style'
$env:WEAVE_EVAL_CACHE_ROOT = 'I:\Latent_Style\eval_cache'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Path "$release\logs" -Force | Out-Null
Copy-Item -LiteralPath "$state\queue_trained.ps1" -Destination "$release\queue.ps1"
Set-Location -LiteralPath $release
& $python "$state\prepare_trained.py" request --release $release --asset-root 'I:\Latent_Style' --output-dir 'E:\WEAVE_ABLATION\trained_e_b1_seed42_20261207'
if ($LASTEXITCODE -ne 0) { throw 'Formal request construction failed' }
foreach ($request in Get-ChildItem -LiteralPath "$release\requests\trained_e_b1_seed42" -Filter '*.json') {
    & $python -u -m src.eval.ablation.trained.runner --config $request.FullName --validate-only
    if ($LASTEXITCODE -ne 0) { throw "Formal request CPU validation failed: $($request.Name)" }
}
'VALIDATED ' + (Get-Date -Format o) | Set-Content -LiteralPath "$release\logs\queue.status" -Encoding UTF8
