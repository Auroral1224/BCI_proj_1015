# Back up lab data (recordings, logs, profiles) from this laptop to the home PC over SSH.
# Run before leaving the lab:  double-click final\backup_to_home.bat, or
#   powershell -ExecutionPolicy Bypass -File final\backup_to_home.ps1
# Each run goes to a new folder  <Dest>/<yyyyMMdd>/<HHmmss>/{recordings,logs,profiles}
# so nothing on home is ever overwritten (home's own final/ folder is not touched).
param(
    [string]$Remote = "home",
    [string]$Dest = "C:/Users/shine/Desktop/專案們/BCI_final/lab_data"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$now = Get-Date
$target = "$Dest/$($now.ToString('yyyyMMdd'))/$($now.ToString('HHmmss'))"
$dirs = @("recordings", "logs", "profiles") | Where-Object { Test-Path "final\$_" }
if (-not $dirs) { Write-Host "Nothing to back up (final\recordings, logs, profiles all missing)."; exit 0 }

$files = $dirs | ForEach-Object { Get-ChildItem "final\$_" -File -Recurse } | Measure-Object -Property Length -Sum
Write-Host ("== Backup {0} files ({1:N1} MB) from {2} -> {3}:{4}" -f $files.Count, ($files.Sum / 1MB), (Get-Location), $Remote, $target) -ForegroundColor Cyan

# 1. create the target folder on home (home's ssh shell is PowerShell)
ssh $Remote "New-Item -ItemType Directory -Force -Path '$target' | Out-Null"
if ($LASTEXITCODE -ne 0) { Write-Host "[FAIL] cannot reach '$Remote' or create $target (is the laptop online / ssh home working?)" -ForegroundColor Red; exit 1 }

# 2. copy each folder
$failed = @()
foreach ($d in $dirs) {
    Write-Host "  scp final\$d ..."
    scp -r -q "final\$d" "${Remote}:$target/"
    if ($LASTEXITCODE -ne 0) { $failed += $d }
}

# 3. verify: count files on home
$remoteCount = ssh $Remote "(Get-ChildItem -Path '$target' -File -Recurse | Measure-Object).Count"
Write-Host "  files on home: $remoteCount (local: $($files.Count))"
if ($failed -or ([int]$remoteCount -ne $files.Count)) {
    Write-Host "[FAIL] copy incomplete: $($failed -join ', ')  -- keep the laptop data and retry." -ForegroundColor Red
    exit 1
}
Write-Host "[OK] backed up to ${Remote}:$target" -ForegroundColor Green
