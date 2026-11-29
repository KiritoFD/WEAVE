param(
    [ValidateSet('Plan', 'Audit', 'Execute')]
    [string]$Mode = 'Plan',
    [switch]$AllowSharedGpu
)

$ErrorActionPreference = 'Stop'
$Repo = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$Python = (Get-Command python -ErrorAction Stop).Source
$Config = Join-Path $Repo 'docs/system/optimization/training/stage1_config.json'
$Out = Join-Path $Repo 'runs/stage1_recipe'

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TORCH_HOME = Join-Path (Split-Path $Repo -Parent) 'eval_cache/torch'
$env:WEAVE_EVAL_CACHE_ROOT = Join-Path (Split-Path $Repo -Parent) 'eval_cache'
Set-Location -LiteralPath $Repo

switch ($Mode) {
    'Plan' {
        & $Python -m exp.stage1_recipe.queue --config $Config
        exit $LASTEXITCODE
    }
    'Audit' {
        & $Python -m exp.stage1_recipe.queue --config $Config --preflight
        exit $LASTEXITCODE
    }
    'Execute' {
        $workers = @(Get-CimInstance Win32_Process | Where-Object {
            $_.Name -match '^python' -and $_.CommandLine -match 'exp\.stage1_recipe'
        })
        if ($workers.Count) {
            throw "Stage-one Python process already exists: $($workers.ProcessId -join ',')"
        }
        $tmux = Get-Command tmux -ErrorAction Stop
        & $tmux.Source has-session -t weave-stage1 2>$null
        $session = ($LASTEXITCODE -eq 0)
        if ($session) { throw 'tmux session weave-stage1 already exists; inspect it before continuing' }

        $queueArgs = @('-u', '-m', 'exp.stage1_recipe.queue', '--config', $Config, '--execute')
        if ($AllowSharedGpu) { $queueArgs += '--allow-shared-gpu' }
        $quotedArgs = ($queueArgs | ForEach-Object { "'$_'" }) -join ' '
        $runner = "`$env:PYTHONIOENCODING='utf-8'; `$env:PYTHONUTF8='1'; `$env:HF_HUB_OFFLINE='1'; `$env:TRANSFORMERS_OFFLINE='1'; `$env:TORCH_HOME='$env:TORCH_HOME'; `$env:WEAVE_EVAL_CACHE_ROOT='$env:WEAVE_EVAL_CACHE_ROOT'; Set-Location -LiteralPath '$Repo'; & '$Python' $quotedArgs *> 'runs/stage1_recipe/tmux_console.log'"
        & $tmux.Source new-session -d -s weave-stage1 -c $Repo -- powershell.exe -NoProfile -NoExit -Command $runner
        if ($LASTEXITCODE -ne 0) { throw "tmux new-session failed: $LASTEXITCODE" }
        & $tmux.Source has-session -t weave-stage1
        if ($LASTEXITCODE -ne 0) { throw 'tmux session failed to persist' }
        Write-Output 'Started tmux session weave-stage1. Inspect with: tmux attach -t weave-stage1'
    }
}
