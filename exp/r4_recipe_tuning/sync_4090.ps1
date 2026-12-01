param(
    [string]$HostName = '4090',
    [string]$RemoteRoot = '/root/Workspace/WEAVE',
    [string]$RemotePython = '/opt/conda/envs/cu121/bin/python'
)
$ErrorActionPreference = 'Stop'
if ($RemoteRoot -notmatch '^/[A-Za-z0-9_./-]+$' -or $RemotePython -notmatch '^/[A-Za-z0-9_./-]+$') {
    throw 'RemoteRoot and RemotePython must be absolute POSIX paths without shell metacharacters'
}
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$Python = (Get-Command python -ErrorAction Stop).Source
& $Python -m exp.r4_recipe_tuning.continuation.manifests.write_sync_manifest | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Unable to write complete R4.1 sync manifest' }
$ManifestRelative = 'exp/r4_recipe_tuning/continuation/manifests/source_manifest.json'
$ManifestPath = Join-Path $RepoRoot $ManifestRelative
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json -AsHashtable
$PythonFiles = @($Manifest.Keys) + @($ManifestRelative)
foreach ($Relative in $PythonFiles) {
    if ($Relative -notmatch '^(?:exp|src|tools|docs|tests)/[A-Za-z0-9_./-]+\.(?:py|json|ps1|sh|md)$' -and $Relative -ne 'paths.py') {
        throw "Non-source path rejected from R4.1 sync manifest: $Relative"
    }
    if ($Relative.Split('/') -contains '..') { throw "Parent path rejected: $Relative" }
}
$LocalHashes = @{}
foreach ($Relative in $PythonFiles) {
    $Absolute = Join-Path $RepoRoot $Relative
    if ((Get-Item -LiteralPath $Absolute).Length -gt 10MB) { throw "Oversized source file rejected: $Relative" }
    $LocalHashes[$Relative] = (Get-FileHash -LiteralPath $Absolute -Algorithm SHA256).Hash.ToLowerInvariant()
}
$RemoteLines = foreach ($Relative in $PythonFiles) {
    $Remote = "$RemoteRoot/$Relative"
    "test -f '$Remote' && sha256sum '$Remote' || echo MISSING '$Relative'"
}
$RemoteScript = $RemoteLines -join '; '
$RemoteOutput = ssh $HostName $RemoteScript
if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect remote R4.1 hashes' }
$RemoteHashes = @{}
foreach ($Line in $RemoteOutput) {
    if ($Line -match '^([0-9a-f]{64})\s+(.+)$') { $RemoteHashes[$Matches[2].Substring($RemoteRoot.Length + 1)] = $Matches[1] }
}

$Diffs = foreach ($Relative in $PythonFiles) {
    if (-not $RemoteHashes.ContainsKey($Relative) -or $RemoteHashes[$Relative] -ne $LocalHashes[$Relative]) {
        $Relative
    }
}
if ($Diffs.Count -gt 0) {
    $Stage = Join-Path $env:TEMP ("weave_r4_sync_" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $Stage | Out-Null
    $UploadFiles = @($Diffs | Select-Object -Unique)
    $Archive = Join-Path $Stage 'r4_source_delta.tar'
    $ListPath = Join-Path $Stage 'source_paths.txt'
    [System.IO.File]::WriteAllLines($ListPath, $UploadFiles, [System.Text.UTF8Encoding]::new($false))
    tar -cf $Archive -C $RepoRoot -T $ListPath
    if ($LASTEXITCODE -ne 0) { throw 'Unable to pack R4.1 source delta' }
    if ((Get-Item -LiteralPath $Archive).Length -gt 32MB) { throw 'R4.1 source delta exceeded the source-only archive limit' }
    $RemoteArchive = "/tmp/weave_r4_source_$([guid]::NewGuid().ToString('N')).tar"
    scp $Archive "${HostName}:$RemoteArchive"
    if ($LASTEXITCODE -ne 0) { throw 'R4.1 source archive upload failed' }
    $Extract = "mkdir -p '$RemoteRoot' && tar -xf '$RemoteArchive' -C '$RemoteRoot'"
} else {
    $Extract = ':'
}

# Only overlay whitelisted source/config/test files. No remote recursive
# deletion or replacement of the run/cache/weight trees is performed.
$VerifySource = 'import hashlib,json,pathlib,sys; d=json.loads(pathlib.Path("' + $ManifestRelative + '").read_text()); bad=[k for k,v in d.items() if not pathlib.Path(k).exists() or hashlib.sha256(pathlib.Path(k).read_bytes()).hexdigest()!=v]; print("HASH_OK" if not bad else "HASH_MISMATCH\\n"+"\\n".join(bad)); sys.exit(bool(bad))'
$VerifyBase64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($VerifySource))
$VerifyCommand = "$RemotePython -c `"import base64; exec(base64.b64decode('$VerifyBase64'))`""
$RemoteCheck = ssh $HostName "$Extract && cd '$RemoteRoot' && $VerifyCommand"
if ($LASTEXITCODE -ne 0) { throw 'Remote post-sync verification command failed' }
if ($RemoteCheck -notcontains 'HASH_OK') { throw '4090 post-sync hash verification failed' }
if ($Stage) {
    $TempRoot = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
    $StageFull = [System.IO.Path]::GetFullPath($Stage)
    if (-not $StageFull.StartsWith($TempRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove staging path outside TEMP: $StageFull"
    }
    Remove-Item -LiteralPath $StageFull -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host 'Code sync finished. Run preflight and tmux launcher only after GPU is idle.'
