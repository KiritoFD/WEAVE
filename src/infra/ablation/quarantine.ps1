$ErrorActionPreference = 'Stop'
$output = 'E:\WEAVE_ABLATION\phase_a_full_20261207'
$release = 'I:\Latent_Style\WEAVE_ABLATION_20261207'
$state = 'E:\WEAVE_ABLATION\maintenance'
if (@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' }).Count) { throw 'Python worker is still alive' }
if ((& nvidia-smi --query-gpu=uuid --format=csv,noheader).Trim() -ne 'GPU-e5246026-3194-ef25-6d57-b0d17d33c780') { throw 'Wrong GPU' }
$manifest = Get-Content -LiteralPath "$output\run_manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($entry in $manifest.code.PSObject.Properties) {
    if ((Get-FileHash -LiteralPath (Join-Path $release $entry.Name) -Algorithm SHA256).Hash.ToLower() -ne $entry.Value) { throw "Source changed: $($entry.Name)" }
}
$archive = [IO.Path]::GetFullPath((Join-Path $state ('unmanifested-' + (Get-Date -Format yyyyMMddTHHmmss))))
if (-not $archive.StartsWith([IO.Path]::GetFullPath($state) + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Archive outside maintenance' }
New-Item -ItemType Directory -Path $archive | Out-Null
$records = @()
foreach ($arm in Get-ChildItem -LiteralPath "$output\png" -Directory) {
    $metaPath = Join-Path $arm.FullName 'meta.json'
    $meta = Get-Content -LiteralPath $metaPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($meta.complete) { continue }
    $registered = @{}
    foreach ($batch in $meta.batches) {
        foreach ($taskId in $batch.ids) { $registered[$taskId.Replace('/', '__') + '.png'] = $true }
    }
    $targetDir = Join-Path $archive $arm.Name
    New-Item -ItemType Directory -Path $targetDir | Out-Null
    Copy-Item -LiteralPath $metaPath -Destination (Join-Path $targetDir 'meta_before.json')
    foreach ($file in Get-ChildItem -LiteralPath (Join-Path $arm.FullName 'images') -File) {
        if ($registered.ContainsKey($file.Name)) { continue }
        $source = [IO.Path]::GetFullPath($file.FullName)
        $destination = [IO.Path]::GetFullPath((Join-Path $targetDir $file.Name))
        if (-not $source.StartsWith([IO.Path]::GetFullPath($output) + '\', [StringComparison]::OrdinalIgnoreCase) -or -not $destination.StartsWith($archive + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Move outside intended paths' }
        $records += [pscustomobject]@{source=$source; destination=$destination; bytes=$file.Length; sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLower()}
        Move-Item -LiteralPath $source -Destination $destination
    }
}
$receipt = [pscustomobject]@{at=(Get-Date -Format o); reason='Partial PNG files lack registered pixel hashes; preserve before regenerating'; archive=$archive; files=$records; contract=$manifest.contract_sha256}
$receipt | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $archive 'receipt.json') -Encoding UTF8
$receipt | ConvertTo-Json -Depth 5
