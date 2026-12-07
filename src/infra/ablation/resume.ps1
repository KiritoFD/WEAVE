$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$release = 'I:\Latent_Style\WEAVE_ABLATION_20261207'
$state = 'E:\WEAVE_ABLATION\maintenance'
$output = 'E:\WEAVE_ABLATION\phase_a_full_20261207'
$python = 'C:\Program Files\Python312\python.exe'
$workers = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' })
if ($workers.Count) { throw 'A Python worker is already running; do not duplicate GPU work' }
$uuid = & nvidia-smi --query-gpu=uuid --format=csv,noheader
if ($uuid.Trim() -ne 'GPU-e5246026-3194-ef25-6d57-b0d17d33c780') { throw 'Wrong GPU identity' }
$gpuWorkers = @(& nvidia-smi --query-compute-apps=pid --format=csv,noheader)
$desktopApps = @('dwm', 'explorer', 'SearchApp', 'TextInputHost', 'PhoneExperienceHost', 'ShellExperienceHost', 'msedgewebview2', 'hyperConnect', 'GameViewer', 'icslite_system', 'localsend_app', 'networx', 'msedge', 'copilotapp', 'copilotapphost')
foreach ($gpuPid in $gpuWorkers) {
    $gpuProcess = Get-Process -Id ([int]$gpuPid)
    if ($gpuProcess.ProcessName -notin $desktopApps) { throw "Unknown GPU process: $($gpuProcess.ProcessName)" }
}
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
Remove-Item Env:PYTORCH_CUDA_ALLOC_CONF -ErrorAction SilentlyContinue
Remove-Item Env:PYTORCH_ALLOC_CONF -ErrorAction SilentlyContinue
$stamp = Get-Date -Format yyyyMMddTHHmmss
$arguments = @('-u', "$state\handoff.py", '--release', $release, '--output', $output, '--state', $state)
$log = "$state\resume-$stamp.log"
$err = "$state\resume-$stamp.err.log"
'RESUME_RUNNING ' + (Get-Date -Format o) | Set-Content "$release\logs\queue.status"
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $release -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru
[pscustomobject]@{ started_at = (Get-Date -Format o); controller_pid = $process.Id; parent_pid = $PID; log = $log; error_log = $err; release = $release; output = $output } | ConvertTo-Json | Set-Content "$state\resume_receipt.json"
$process.WaitForExit()
$process.Refresh()
if ($process.ExitCode -ne 0) { 'RESUME_FAILED ' + $process.ExitCode | Set-Content "$release\logs\queue.status"; exit $process.ExitCode }
'DONE ' + (Get-Date -Format o) | Set-Content "$release\logs\queue.status"
