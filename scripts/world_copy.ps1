# Copy the training world so a SECOND game instance can load its own file.
#
# Two tModLoader instances must never load the same .wld (both would autosave over
# each other). Run this with both instances CLOSED:
#
#   .\world_copy.cmd                  # RLtraining -> RLtraining2
#   .\world_copy.cmd -Force           # overwrite an existing RLtraining2
#   .\world_copy.cmd -Source X -Target Y

param(
    [string]$Source = 'RLtraining',
    [string]$Target = 'RLtraining2',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$worlds = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Worlds'

$running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'tModLoader\.dll' })
if ($running.Count -gt 0) {
    Write-Host "tModLoader is still running ($($running.Count) processes)." -ForegroundColor Yellow
    Write-Host "Close ALL game instances first: copying a live .wld can produce a corrupt file." -ForegroundColor Yellow
    exit 1
}

$srcWld = Join-Path $worlds "$Source.wld"
$srcTwld = Join-Path $worlds "$Source.twld"
if (-not (Test-Path $srcWld)) {
    Write-Host "source world not found: $srcWld" -ForegroundColor Red
    Write-Host "available worlds:" -ForegroundColor DarkGray
    Get-ChildItem $worlds -Filter *.wld | Select-Object -ExpandProperty BaseName | ForEach-Object { "  $_" }
    exit 1
}

$dstWld = Join-Path $worlds "$Target.wld"
$dstTwld = Join-Path $worlds "$Target.twld"
if ((Test-Path $dstWld) -and -not $Force) {
    Write-Host "$Target.wld already exists (use -Force to overwrite)" -ForegroundColor Yellow
    exit 0
}

Copy-Item $srcWld $dstWld -Force
if (Test-Path $srcTwld) { Copy-Item $srcTwld $dstTwld -Force }
# stale backup files from a previous copy would confuse Terraria's "corrupted save" recovery
foreach ($stale in @("$dstWld.bak", "$dstWld.bak2", "$dstTwld.bak", "$dstTwld.bak2")) {
    if (Test-Path $stale) { Remove-Item $stale -Force }
}

Write-Host "copied: $Source.wld -> $Target.wld" -ForegroundColor Green
Write-Host ("size: {0:N0} bytes" -f (Get-Item $dstWld).Length)
