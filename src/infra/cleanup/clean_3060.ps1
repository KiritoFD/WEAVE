param(
    [string]$InventoryPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..\docs\engineering\data\3060_cleanup_inventory_20261208.json')),
    [string]$ReceiptPath = ('E:\WEAVE_ABLATION\maintenance\cleanup_20261208_' + (Get-Date -Format 'yyyyMMddTHHmmssfff') + '.jsonl'),
    [switch]$Execute
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-StrictMode -Version Latest
$inventory = Get-Content -LiteralPath $InventoryPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ($inventory.schema -ne 'cleave_3060_cleanup_v1') { throw 'Unexpected inventory schema' }
$cacheRoots = @(
    'C:\Users\Administrator\AppData\Local\pip\Cache\http-v2',
    'C:\Users\Administrator\AppData\Local\pip\Cache\wheels',
    'C:\Users\Administrator\AppData\Local\pip\Cache\selfcheck',
    'I:\Latent_Style\WEAVE\.pytest_cache'
)
$transfers = @(
    'E:\WEAVE_ABLATION\maintenance\ablation_e_b1_seed42_20261207T2100.tar.gz',
    'E:\WEAVE_ABLATION\maintenance\trained_payload.zip',
    'E:\WEAVE_ABLATION\maintenance\next_e_b2\ablation_e_b2_seed42.tar.gz',
    'E:\WEAVE_ABLATION\maintenance\next_e_b2\trained_payload.zip'
)

function Assert-UnlinkedPath([string]$Path) {
    $cursor = Get-Item -LiteralPath $Path -Force
    if (-not $cursor.PSIsContainer) {
        if ($cursor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse path: $Path" }
        $cursor = $cursor.Directory
    }
    while ($null -ne $cursor) {
        if ($cursor.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse path: $($cursor.FullName)" }
        $cursor = $cursor.Parent
    }
}

function Assert-Snapshot($Entry) {
    Assert-UnlinkedPath $Entry.path
    $item = Get-Item -LiteralPath $Entry.path -Force
    if ($item.PSIsContainer) { throw "Directory rejected: $($Entry.path)" }
    if ($item.Length -ne $Entry.bytes -or $item.LastWriteTimeUtc -ne [DateTime]::Parse($Entry.last_write_utc).ToUniversalTime()) {
        throw "File changed since audit: $($Entry.path)"
    }
}

$windows = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|wsl|powershell|pwsh|tar|7z|pip|ruff' })
$linux = @(wsl.exe -d Ubuntu-22.04 --exec ps -eo pid,ppid,etimes,args)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect WSL consumers' }
$commands = (@($windows | ForEach-Object { $_.CommandLine }) + $linux) -join "`n"
if ($commands -match '\b(pip|pytest|ruff)\b') { throw 'A cache manager is active' }
if (@($inventory.entries.path | Select-Object -Unique).Count -ne $inventory.entries.Count) { throw 'Duplicate allowlist paths' }
foreach ($entry in $inventory.entries) {
    $full = [IO.Path]::GetFullPath($entry.path)
    if ($full -cne $entry.path) { throw "Noncanonical absolute path: $($entry.path)" }
    foreach ($protected in $inventory.protected_roots) {
        if ($full -eq $protected -or $full.StartsWith($protected + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Protected target: $full"
        }
    }
    if ($entry.category -eq 'installed_transfer') {
        if ($full -cnotin $transfers) { throw "Unknown transfer: $full" }
    } else {
        if ($entry.category -notin @('pip_cache','pytest_cache') -or $entry.approved_root -cnotin $cacheRoots) {
            throw "Unknown cache: $full"
        }
        if (-not $full.StartsWith($entry.approved_root + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw "Cache path escaped approved root: $full"
        }
        if ($full -match '\.(pt|pth|safetensors|png|jpg|jpeg)$') { throw "Research asset rejected: $full" }
    }
    $linuxPath = '/mnt/' + $full.Substring(0,1).ToLowerInvariant() + '/' + $full.Substring(3).Replace('\','/')
    if ($commands.IndexOf($full, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
        $commands.IndexOf($linuxPath, [StringComparison]::OrdinalIgnoreCase) -ge 0) { throw "Active consumer: $full" }
    Assert-Snapshot $entry
}
foreach ($proof in $inventory.archive_proof) {
    $receiptFile = Join-Path $proof.release 'installation_receipt.json'
    $receipt = Get-Content -LiteralPath $receiptFile -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($field in @('original_source_files','frozen_source_files','original_manifest_sha256','trained_payload_sha256','checkpoint_tar_sha256')) {
        if ($receipt.$field -ne $proof.receipt.$field) { throw "Installation receipt changed: $receiptFile" }
    }
    foreach ($member in $proof.members) {
        $item = Get-Item -LiteralPath $member.path
        if ($item.PSIsContainer -or $item.Length -ne $member.bytes) { throw "Installed member missing or changed: $($member.path)" }
    }
    $manifest = Get-Content -LiteralPath (Join-Path $proof.release 'source_manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if (@($manifest.PSObject.Properties).Count -ne $receipt.frozen_source_files) { throw "Installed source count changed: $($proof.release)" }
    foreach ($name in $manifest.PSObject.Properties.Name | Where-Object { $_.StartsWith('src/eval/ablation/trained/') }) {
        if (-not (Test-Path -LiteralPath (Join-Path $proof.release $name) -PathType Leaf)) { throw "Installed payload missing: $name" }
    }
}
$receiptFull = [IO.Path]::GetFullPath($ReceiptPath)
if (-not $receiptFull.StartsWith('E:\WEAVE_ABLATION\maintenance\cleanup_', [StringComparison]::OrdinalIgnoreCase) -or
    [IO.Path]::GetExtension($receiptFull) -ne '.jsonl') { throw 'Receipt must be a cleanup JSONL under maintenance' }
if (Test-Path -LiteralPath $receiptFull) { throw "Existing receipt: $receiptFull" }
Assert-UnlinkedPath (Split-Path $receiptFull -Parent)
$volumesBefore = @(Get-Volume | Where-Object DriveLetter -in E,I,C | Select-Object DriveLetter,SizeRemaining)
@{event='start';time=(Get-Date -Format o);execute=[bool]$Execute;inventory=$InventoryPath;files=$inventory.entries.Count} |
    ConvertTo-Json -Compress | Set-Content -LiteralPath $receiptFull -Encoding UTF8
$removedBytes = 0L
foreach ($entry in $inventory.entries) {
    if ($Execute) {
        Assert-Snapshot $entry
        Remove-Item -LiteralPath $entry.path -Force
        if (Test-Path -LiteralPath $entry.path) { throw "Removal failed: $($entry.path)" }
        $removedBytes += $entry.bytes
    }
    @{event='file';time=(Get-Date -Format o);path=$entry.path;bytes=$entry.bytes;category=$entry.category;deleted=[bool]$Execute;reason=$entry.reason} |
        ConvertTo-Json -Compress | Add-Content -LiteralPath $receiptFull -Encoding UTF8
}
$summary = @{event='complete';time=(Get-Date -Format o);execute=[bool]$Execute;files=$inventory.entries.Count;
    candidate_bytes=($inventory.entries | Measure-Object bytes -Sum).Sum;removed_bytes=$removedBytes;receipt=$receiptFull;
    volumes_before=$volumesBefore;volumes_after=@(Get-Volume | Where-Object DriveLetter -in E,I,C | Select-Object DriveLetter,SizeRemaining)}
$summary | ConvertTo-Json -Depth 4 -Compress | Add-Content -LiteralPath $receiptFull -Encoding UTF8
$summary | ConvertTo-Json -Depth 4
