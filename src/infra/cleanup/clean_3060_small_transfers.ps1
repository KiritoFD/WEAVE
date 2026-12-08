param(
    [switch]$Execute,
    [string]$ReceiptPath = ('E:\WEAVE_ABLATION\maintenance\cleanup_small_e_' + (Get-Date -Format 'yyyyMMddTHHmmssfff') + '.jsonl')
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$maintenance = 'E:\WEAVE_ABLATION\maintenance'
$payload = Join-Path $maintenance 'trained_payload.zip'
$payloadHash = '3c63f588f88fdd25f90f805b8b9a8a25b693285c4255528f73c9e335571fe1cb'
$entries = @(
    @{family='B1'; seed=43; bytes=329422724; hash='57438025159d1664db5d6ccc11f2115d1b971fd8e9a5f200e127354b5d6350ec'},
    @{family='B2'; seed=43; bytes=247173957; hash='da3570d2a8a3df26bcd66fc65f49790477039b3bfa04931a3ce3579f11b2358f'},
    @{family='B1'; seed=44; bytes=329485482; hash='d309f71142a3f27063fa8460aab576c141b4bae7dfcaa1ffcc3b59f9e25751da'},
    @{family='B2'; seed=44; bytes=247201607; hash='3dfb6d069c76c7166534fa4624e3cb384b6dfe6319f13cca044695f9d0777bbe'}
)
$processes = @(Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }) -join "`n"
$files = @()
foreach ($entry in $entries) {
    $name = 'small_e_' + $entry.family + '_seed' + $entry.seed + '_20261208.tar.gz'
    $path = Join-Path (Join-Path $maintenance 'exports') $name
    $release = 'I:\Latent_Style\WEAVE_ABLATION_EVAL_SMALL_' + $entry.family + '_S' + $entry.seed + '_20261208'
    $receipt = Get-Content -LiteralPath (Join-Path $release 'installation_receipt.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($receipt.frozen_source_files -ne 1259 -or $receipt.checkpoint_tar_sha256 -ne $entry.hash -or
        $receipt.trained_payload_sha256 -ne $payloadHash) { throw "Installation receipt mismatch: $release" }
    $source = Get-Content -LiteralPath (Join-Path $release 'source_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if (@($source.PSObject.Properties).Count -ne 1259) { throw "Source manifest mismatch: $release" }
    $request = Join-Path $release ('requests\trained_e_' + $entry.family.ToLowerInvariant() + '_seed' + $entry.seed + '.json')
    if (-not (Test-Path -LiteralPath $request -PathType Leaf)) { throw "Request missing: $request" }
    $file = Get-Item -LiteralPath $path -Force
    if ($file.PSIsContainer -or ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $file.Length -ne $entry.bytes) {
        throw "Transfer changed: $path"
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.hash) { throw "Transfer SHA mismatch: $path" }
    if ($processes.IndexOf($path, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw "Active transfer consumer: $path" }
    $files += [pscustomobject]@{path=$path; bytes=$file.Length; sha256=$entry.hash; release=$release}
}
$payloadItem = Get-Item -LiteralPath $payload -Force
if ($payloadItem.PSIsContainer -or ($payloadItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    (Get-FileHash -LiteralPath $payload -Algorithm SHA256).Hash.ToLowerInvariant() -ne $payloadHash -or
    $processes.IndexOf($payload, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw 'Payload changed or active' }
$files += [pscustomobject]@{path=$payload; bytes=$payloadItem.Length; sha256=$payloadHash; release='four validated releases'}

$receiptFull = [IO.Path]::GetFullPath($ReceiptPath)
if (-not $receiptFull.StartsWith($maintenance + '\cleanup_small_e_', [StringComparison]::OrdinalIgnoreCase) -or
    [IO.Path]::GetExtension($receiptFull) -ne '.jsonl' -or (Test-Path -LiteralPath $receiptFull)) { throw 'Invalid receipt path' }
$before = (Get-Volume -DriveLetter E).SizeRemaining
@{event='start';time=(Get-Date -Format o);execute=[bool]$Execute;files=$files.Count} |
    ConvertTo-Json -Compress | Set-Content -LiteralPath $receiptFull -Encoding UTF8
$removed = 0L
foreach ($file in $files) {
    if ($Execute) {
        if ((Get-FileHash -LiteralPath $file.path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $file.sha256) { throw "Transfer changed: $($file.path)" }
        Remove-Item -LiteralPath $file.path -Force
        if (Test-Path -LiteralPath $file.path) { throw "Removal failed: $($file.path)" }
        $removed += $file.bytes
    }
    @{event='file';path=$file.path;bytes=$file.bytes;sha256=$file.sha256;deleted=[bool]$Execute;release=$file.release} |
        ConvertTo-Json -Compress | Add-Content -LiteralPath $receiptFull -Encoding UTF8
}
@{event='complete';time=(Get-Date -Format o);execute=[bool]$Execute;files=$files.Count;
  candidate_bytes=($files | Measure-Object bytes -Sum).Sum;removed_bytes=$removed;
  e_free_before=$before;e_free_after=(Get-Volume -DriveLetter E).SizeRemaining} |
    ConvertTo-Json -Compress | Add-Content -LiteralPath $receiptFull -Encoding UTF8
Write-Output "CLEANUP execute=$Execute files=$($files.Count) removed_bytes=$removed receipt=$receiptFull"
