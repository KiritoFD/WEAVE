param([switch]$Worker)
$ErrorActionPreference='Stop'
$repo=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
Set-Location -LiteralPath $repo
$out=Join-Path $repo 'runs/paper_evidence_r3/s1'
New-Item -ItemType Directory -Path $out -Force | Out-Null
if(-not $Worker){
    $jobs=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python' -and $_.CommandLine -match 'exp\.paper_evidence'})
    if($jobs.Count){throw 'Evidence worker already exists'}
    & tmux has-session -t cleave-r3-s1 2>$null
    if($LASTEXITCODE -eq 0){throw 'tmux session cleave-r3-s1 exists'}
    & tmux new-session -d -s cleave-r3-s1 -c $repo -- powershell.exe -NoProfile -NoExit -ExecutionPolicy Bypass -File "$PSScriptRoot/run_s1.ps1" -Worker
    if($LASTEXITCODE -ne 0){throw 'tmux launch failed'}
    exit 0
}
$env:PYTHONUTF8='1';$env:PYTHONIOENCODING='utf-8'
$env:TORCH_HOME=Join-Path (Split-Path $repo -Parent) 'eval_cache/torch'
$env:WEAVE_EVAL_CACHE_ROOT=Join-Path (Split-Path $repo -Parent) 'eval_cache'
$env:OMP_NUM_THREADS='4';$env:MKL_NUM_THREADS='4'
foreach($stage in @('reconstruct','score')){
    & python -u -m exp.paper_evidence.same150 --stage $stage *> (Join-Path $out "A3_$stage.log")
    if($LASTEXITCODE -ne 0){throw "A3 $stage failed: $LASTEXITCODE"}
}
