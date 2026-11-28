# Prepare N parallel training instances: copies the training world N-1 times.
#
#   .\setup_parallel.cmd               # 3 instances: RLtraining + RLtraining2 + RLtraining3
#   .\setup_parallel.cmd -Count 2      # 2 instances
#   .\setup_parallel.cmd -Count 3 -Force
#
# Run with ALL game instances closed (copying a live .wld can corrupt it).
# After this, start instance 1 normally (Steam) and the extras with launch_instance.cmd.

param(
    [int]$Count = 3,
    [string]$Source = 'RLtraining',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
if ($Count -lt 1 -or $Count -gt 4) {
    Write-Host "-Count must be 1..4 (RAM limits: ~1.2 GB per extra instance)" -ForegroundColor Red
    exit 1
}

$worlds = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Worlds'
$running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'tModLoader\.dll' })
if ($running.Count -gt 0) {
    Write-Host "tModLoader is still running ($($running.Count) processes). Close ALL instances first." -ForegroundColor Yellow
    exit 1
}

$srcWld = Join-Path $worlds "$Source.wld"
$srcTwld = Join-Path $worlds "$Source.twld"
if (-not (Test-Path $srcWld)) {
    Write-Host "source world not found: $srcWld" -ForegroundColor Red
    exit 1
}

for ($i = 2; $i -le $Count; $i++) {
    $name = "$Source$i"
    $dstWld = Join-Path $worlds "$name.wld"
    $dstTwld = Join-Path $worlds "$name.twld"
    if ((Test-Path $dstWld) -and -not $Force) {
        Write-Host "$name.wld already exists (use -Force to overwrite)" -ForegroundColor Yellow
        continue
    }
    Copy-Item $srcWld $dstWld -Force
    if (Test-Path $srcTwld) { Copy-Item $srcTwld $dstTwld -Force }
    foreach ($stale in @("$dstWld.bak", "$dstWld.bak2", "$dstTwld.bak", "$dstTwld.bak2")) {
        if (Test-Path $stale) { Remove-Item $stale -Force }
    }
    Write-Host ("world ready: {0}.wld ({1:N0} bytes)" -f $name, (Get-Item $dstWld).Length) -ForegroundColor Green
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. start the main instance normally (Steam)  -> load $Source          (port 17555)"
for ($i = 2; $i -le $Count; $i++) {
    $port = 17554 + $i
    Write-Host "  $i. .\launch_instance.cmd -Port $port  -> load $Source$i   (port $port)"
}
Write-Host ""
Write-Host "Then just tell the agent; it detects the ports and starts parallel training."
