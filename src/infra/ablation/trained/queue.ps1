param(
    [string]$Release = 'I:\Latent_Style\WEAVE_ABLATION_EVAL_20261207',
    [string]$RequestGroup = 'trained_e_b1_seed42',
    [int]$ExpectedCount = 8,
    [string]$WaitForRelease = ''
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$python = 'C:\Program Files\Python312\python.exe'
while ($WaitForRelease) {
    $upstream = [IO.File]::ReadAllText("$WaitForRelease\logs\queue.status")
    if ($upstream.StartsWith('TRAINED_E_TEST750_DONE ')) { break }
    if ($upstream -match '_FAILED') { throw 'Upstream evaluation failed; do not launch' }
    'WAIT_FOR_UPSTREAM ' + (Get-Date -Format o) | Set-Content -LiteralPath "$release\logs\queue.status" -Encoding UTF8
    Start-Sleep -Seconds 30
}
$gpuLease = [IO.File]::Open('E:\WEAVE_ABLATION\maintenance\trained_gpu.lock',
    [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
$workers = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' })
if ($workers.Count) { throw 'A Python worker exists; do not duplicate GPU work' }
$uuid = & nvidia-smi --query-gpu=uuid --format=csv,noheader
if ($uuid.Trim() -ne 'GPU-e5246026-3194-ef25-6d57-b0d17d33c780') { throw 'Wrong GPU identity' }
Set-Location -LiteralPath $release
$env:PYTHONPATH = $release
$env:WEAVE_ROOT = $release
$env:WEAVE_ASSET_ROOT = 'I:\Latent_Style'
$env:WEAVE_EVAL_CACHE_ROOT = 'I:\Latent_Style\eval_cache'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:WEAVE_CSD_FP16 = '0'
Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue
Remove-Item Env:PYTORCH_ALLOC_CONF -ErrorAction SilentlyContinue
$requests = @(Get-ChildItem -LiteralPath "$release\requests\$RequestGroup" -Filter '*.json' | Sort-Object Name)
if ($requests.Count -ne $ExpectedCount -or $ExpectedCount -le 0) { throw 'Fixed checkpoint request count mismatch' }
foreach ($mode in @('generate','score')) {
    foreach ($request in $requests) {
        $name = $request.BaseName
        ($mode.ToUpper() + '_RUNNING ' + $name + ' ' + (Get-Date -Format o)) | Set-Content -LiteralPath "$release\logs\queue.status" -Encoding UTF8
        $arguments = @('-u','-m','src.eval.ablation.trained.runner','--config',$request.FullName,'--device','cuda:0',"--$mode-only")
        $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $release -RedirectStandardOutput "$release\logs\$mode-$name.log" -RedirectStandardError "$release\logs\$mode-$name.err.log" -WindowStyle Hidden -Wait -PassThru
        if ($process.ExitCode -ne 0) {
            ($mode.ToUpper() + '_FAILED ' + $name + ' ' + $process.ExitCode) | Set-Content -LiteralPath "$release\logs\queue.status" -Encoding UTF8
            exit $process.ExitCode
        }
    }
}
$gpuLease.Dispose()
'TRAINED_E_TEST750_DONE ' + (Get-Date -Format o) | Set-Content -LiteralPath "$release\logs\queue.status" -Encoding UTF8
