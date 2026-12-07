param([string]$Release, [string]$RequestGroup, [string]$Socket, [string]$Session)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$aggregate = [IO.File]::ReadAllText("$Release\requests\$RequestGroup.json") | ConvertFrom-Json
$checkpoints = @(foreach ($checkpoint in $aggregate.checkpoints) {
    $output = Join-Path $aggregate.output_dir $checkpoint.name
    $png = @()
    $meta = @()
    $evals = @()
    $receipts = @()
    if (Test-Path -LiteralPath $output) {
        $png = @(Get-ChildItem -LiteralPath $output -Recurse -File -Filter '*.png')
        $meta = @(Get-ChildItem -LiteralPath $output -Recurse -File -Filter 'meta.json')
        $evals = @(Get-ChildItem -LiteralPath $output -Recurse -File -Filter 'eval.json')
        $receipts = @(Get-ChildItem -LiteralPath $output -Recurse -File -Filter 'score_receipt.json')
    }
    [ordered]@{name=$checkpoint.name; png_count=$png.Count; meta_count=$meta.Count;
        eval_count=$evals.Count; score_receipt_count=$receipts.Count;
        manifest_present=(Test-Path -LiteralPath "$output\run_manifest.json")}
})
$logs = @(Get-ChildItem -LiteralPath "$Release\logs" -File -Filter '*.log' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 2 | ForEach-Object {
        [ordered]@{path=$_.FullName; last_write=$_.LastWriteTime.ToString('o');
            tail=@(Get-Content -LiteralPath $_.FullName -Tail 12 | ForEach-Object { $_.ToString() })}
    })
$tmux = @(wsl -d Ubuntu-22.04 --exec tmux -L $Socket list-panes -t $Session -F '#{pane_pid} #{pane_dead} #{pane_current_command}')
$tmuxExit = $LASTEXITCODE
[ordered]@{
    checked_at=(Get-Date -Format o); hostname=$env:COMPUTERNAME;
    gpu=@(& nvidia-smi --query-gpu=uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader);
    workers=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } |
        Select-Object ProcessId,ParentProcessId,CommandLine);
    queue=[IO.File]::ReadAllText("$Release\logs\queue.status");
    checkpoints=$checkpoints; logs=$logs; tmux=$tmux; tmux_exit=$tmuxExit;
    installation=([IO.File]::ReadAllText("$Release\installation_receipt.json") | ConvertFrom-Json)
} | ConvertTo-Json -Depth 6 -Compress
