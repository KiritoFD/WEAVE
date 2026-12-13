$ErrorActionPreference = 'Stop'
$taskName = 'WEAVE-3060-WSL-Keepalive'
$taskUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$wsl = (Get-Command wsl.exe -ErrorAction Stop).Source
$action = New-ScheduledTaskAction -Execute $wsl -Argument '-d Ubuntu-22.04 --exec sleep infinity'
$principal = New-ScheduledTaskPrincipal -UserId $taskUser -LogonType S4U -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -StartWhenAvailable
if (-not (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue)) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings $settings -Description 'Keep the WEAVE user WSL host alive for tmux; no GPU work' | Out-Null
}
if ((Get-ScheduledTask -TaskName $taskName).State -ne 'Running') {
    Start-ScheduledTask -TaskName $taskName
}
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
