# Registers the clippergod scheduler to start at logon (Windows Task Scheduler).
#   powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# Remove it again with:  Unregister-ScheduledTask -TaskName clippergod -Confirm:$false
#
# Optional switches:
#   -StartNow      also start the task immediately after registering
#   -RunTime 09:00 register it to start at a fixed time instead of at logon
param(
    [switch]$StartNow,
    [string]$RunTime = ""
)

$ErrorActionPreference = "Stop"
$taskName = "clippergod"

# --- resolve the python interpreter that owns the .venv ------------------------
$scriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$project    = (Resolve-Path (Join-Path $scriptsDir "..")).Path
$venvPython = (Resolve-Path (Join-Path $scriptsDir "..\..\..\.venv\Scripts\pythonw.exe")).Path
if (-not (Test-Path $venvPython)) { throw "pythonw.exe not found at $venvPython" }

Write-Host "project : $project"
Write-Host "python  : $venvPython"

$action = New-ScheduledTaskAction -Execute $venvPython `
    -Argument "-m cg loop" -WorkingDirectory $scriptsDir

if ($RunTime) {
    $trigger = New-ScheduledTaskTrigger -Daily -At $RunTime
    Write-Host "trigger : daily at $RunTime"
} else {
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
    Write-Host "trigger : at logon ($env:USERNAME)"
}

# Do not run two schedulers at once; stop the old one when a new run starts.
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)

if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    Write-Host "removed previous task"
}

Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger `
    -Settings $settings `
    -Description "clippergod: discover, cut, caption and export short clips on schedule" | Out-Null

Write-Host "registered task '$taskName'"
if ($StartNow) {
    Start-ScheduledTask -TaskName $taskName
    Write-Host "started"
}
Write-Host ""
Write-Host "Check it:   Get-ScheduledTask -TaskName $taskName | Get-ScheduledTaskInfo"
Write-Host "Preview:    ..\..\..\.venv\Scripts\python.exe -m cg status"
Write-Host "Remove:     Unregister-ScheduledTask -TaskName $taskName -Confirm:`$false"
