$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$release = 'I:\Latent_Style\WEAVE_ABLATION_20261207'
$output = 'E:\WEAVE_ABLATION\phase_a_full_20261207'
$manifest = Get-Content -LiteralPath "$output\run_manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$code = @($manifest.code.PSObject.Properties | ForEach-Object {
    $path = Join-Path $release $_.Name
    [pscustomobject]@{ path = $_.Name; matches = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower() -eq $_.Value }
})
$processes = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|powershell|wsl|tmux).*' })
$workers = @($processes | Where-Object {
    ($_.CommandLine -like '*src.eval.ablation.runner*' -or $_.CommandLine -like '*maintenance*handoff.py*') -and $_.CommandLine -like "*$output*"
} | Select-Object ProcessId, ParentProcessId, Name)
$related = @($processes | Where-Object {
    $_.CommandLine -like "*$release*" -or $_.CommandLine -like "*$output*" -or $_.ParentProcessId -in $workers.ProcessId
} | Select-Object ProcessId, ParentProcessId, Name)
$arms = @(Get-ChildItem -LiteralPath "$output\png" -Directory | ForEach-Object {
    $metaPath = Join-Path $_.FullName 'meta.json'
    $meta = Get-Content -LiteralPath $metaPath -Raw -Encoding UTF8 | ConvertFrom-Json
    [pscustomobject]@{
        name = $meta.arm; written = [int](($meta.batches | ForEach-Object { $_.ids.Count } | Measure-Object -Sum).Sum)
        expected = $meta.n_tasks; complete = $meta.complete
        updated = (Get-Item -LiteralPath $metaPath).LastWriteTime.ToString('o')
    }
})
$evalFiles = @()
if (Test-Path -LiteralPath "$output\measured") {
    $evalFiles = @(Get-ChildItem -LiteralPath "$output\measured" -Recurse -Filter eval.json | ForEach-Object {
        [pscustomobject]@{ arm = $_.Directory.Name; bytes = $_.Length; updated = $_.LastWriteTime.ToString('o') }
    })
}
$summaries = @(Get-ChildItem -LiteralPath $output -Filter '*_summary.json' | Select-Object -ExpandProperty Name)
$ErrorActionPreference = 'Continue'
$tmux = @(& wsl.exe -d Ubuntu-22.04 --exec tmux -L weave_ablation_20261207 list-panes -t weave-ablation -F '#{pane_pid}:#{pane_dead}:#{pane_current_command}' 2>&1 | ForEach-Object { "$_" })
$tmuxExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$gpu = @(& nvidia-smi --query-gpu=uuid,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits)
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed' }
$gpuProcesses = @(& nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
$disk = @('E:\', 'I:\' | ForEach-Object {
    $drive = [IO.DriveInfo]::new($_)
    [pscustomobject]@{ drive = $_; free_bytes = $drive.AvailableFreeSpace; used_bytes = $drive.TotalSize - $drive.AvailableFreeSpace }
})
$logPath = "$release\logs\full.log"
$errorPath = "$release\logs\full.err.log"
$resumePath = 'E:\WEAVE_ABLATION\maintenance\resume_receipt.json'
if (Test-Path -LiteralPath $resumePath) {
    $resume = Get-Content -LiteralPath $resumePath -Raw -Encoding UTF8 | ConvertFrom-Json
    $logPath = $resume.log; $errorPath = $resume.error_log
}
$logTail = @(Get-Content -LiteralPath $logPath -Tail 230 -Encoding UTF8 | ForEach-Object { $_.ToString() })
$errorTail = @(Get-Content -LiteralPath $errorPath -Tail 20 -Encoding UTF8 | ForEach-Object { $_.ToString() })
[pscustomobject]@{
    checked_at = (Get-Date -Format o); hostname = $env:COMPUTERNAME
    release = $release; output = $output; contract_sha256 = $manifest.contract_sha256
    manifest_sha256 = (Get-FileHash -LiteralPath "$output\run_manifest.json" -Algorithm SHA256).Hash.ToLower()
    queue_status = (Get-Content -LiteralPath "$release\logs\queue.status" -Raw).Trim()
    workers = $workers; related_processes = $related
    other_processes = @($processes | Select-Object ProcessId, ParentProcessId, Name)
    tmux = $tmux; tmux_exit = $tmuxExit; gpu = $gpu; gpu_processes = $gpuProcesses; disk = $disk
    arms = $arms; eval_files = $evalFiles; family_summaries = $summaries; code = $code
    log_tail = $logTail; error_tail = $errorTail
} | ConvertTo-Json -Depth 8 -Compress
