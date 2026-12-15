# Stop Windows from powering down the Bluetooth link to the car (run once per laptop, as administrator).
#
#   1. Bluetooth adapter: untick "Allow the computer to turn off this device to save power"
#   2. USB selective suspend: off (plugged in and on battery) in the active power plan
#      (most laptop Bluetooth adapters sit on internal USB, so this also suspends them)
#
# Usage (PowerShell opened with "Run as administrator"):
#   powershell -ExecutionPolicy Bypass -File final\bt_power_fix.ps1           # check + fix
#   powershell -ExecutionPolicy Bypass -File final\bt_power_fix.ps1 -Check    # only report
#
# Undo: Device Manager > Bluetooth > your adapter > Power Management (tick the box again);
#       powercfg /setacvalueindex SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 48e6b7a6-50f5-4782-a5d4-53bb8f07e226 1
#       (same with /setdcvalueindex), then powercfg /setactive SCHEME_CURRENT

param([switch]$Check)

$USB_SUB = '2a737441-1930-4402-8d77-b2bebba308a3'
$USB_SS  = '48e6b7a6-50f5-4782-a5d4-53bb8f07e226'

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $Check -and -not $admin) {
    Write-Host "Run this from a PowerShell opened with 'Run as administrator' (or add -Check to only report)." -ForegroundColor Yellow
    exit 1
}

$radios = Get-PnpDevice -Class Bluetooth -PresentOnly -ErrorAction SilentlyContinue |
    Where-Object { $_.InstanceId -match '^(USB|PCI)\\' }
if (-not $radios) { Write-Host "No Bluetooth adapter found." -ForegroundColor Yellow }
$pm = Get-CimInstance -Namespace root\wmi -ClassName MSPower_DeviceEnable -ErrorAction SilentlyContinue

foreach ($r in $radios) {
    $e = $pm | Where-Object { $_.InstanceName -like ($r.InstanceId + '*') } | Select-Object -First 1
    if ($e -eq $null) { Write-Host "$($r.FriendlyName): no power-management setting"; continue }
    if (-not $e.Enable) { Write-Host "$($r.FriendlyName): power saving already off" -ForegroundColor Green; continue }
    if ($Check) { Write-Host "$($r.FriendlyName): Windows MAY TURN IT OFF to save power" -ForegroundColor Yellow; continue }
    Set-CimInstance -InputObject $e -Property @{ Enable = $false }
    Write-Host "$($r.FriendlyName): power saving turned off" -ForegroundColor Green
}

$q = powercfg /q SCHEME_CURRENT $USB_SUB $USB_SS
$vals = @(($q | Select-String -Pattern '0x[0-9a-fA-F]{8}' -AllMatches).Matches.Value)
if ($vals.Count -ge 2) {
    $ac = [Convert]::ToInt32($vals[-2], 16); $dc = [Convert]::ToInt32($vals[-1], 16)
    if ($ac -eq 0 -and $dc -eq 0) {
        Write-Host "USB selective suspend: already off" -ForegroundColor Green
    } elseif ($Check) {
        Write-Host "USB selective suspend: ON (plugged in $ac, battery $dc)" -ForegroundColor Yellow
    } else {
        powercfg /setacvalueindex SCHEME_CURRENT $USB_SUB $USB_SS 0
        powercfg /setdcvalueindex SCHEME_CURRENT $USB_SUB $USB_SS 0
        powercfg /setactive SCHEME_CURRENT
        Write-Host "USB selective suspend: turned off (plugged in and battery)" -ForegroundColor Green
    }
} else {
    Write-Host "USB selective suspend: setting not found in this power plan"
}
if (-not $Check) { Write-Host "Done. Turn Bluetooth off and on once (or reboot) so the adapter picks it up." }
