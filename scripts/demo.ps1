# Watch the trained agent fight Master Skeletron (demo, no training).
#
# The game must be running with the training world loaded (any of the
# RLtraining / RLtraining2 / RLtraining3 windows works).
#
#   .\demo.cmd                       # 5 episodes with the r10 model on port 17555
#   .\demo.cmd -Episodes 10
#   .\demo.cmd -Port 17556 -Model ..\checkpoints\r10\ppo_skeletron_final.zip
#
# It plays one episode at a time, printing win/loss, kill time, damage dealt and
# how many Skeletron hands were destroyed. Just watch the game window.

param(
    [string]$Model = '',
    [int]$Episodes = 5,
    [int]$Port = 17555,
    [double]$HpScale = 1.0,
    [double]$DmgScale = 1.0
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$pyRoot = Join-Path $root 'python'
if ($Model -eq '') { $Model = Join-Path $root 'checkpoints\r10\ppo_skeletron_final.zip' }
if (-not (Test-Path $Model)) {
    Write-Host "model not found: $Model" -ForegroundColor Red
    exit 1
}
if (-not (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) {
    Write-Host "no game instance listening on $Port - load the training world first" -ForegroundColor Red
    exit 1
}

Push-Location $pyRoot
try {
    Write-Host "demo: $Model" -ForegroundColor Green
    Write-Host "boss HP x$HpScale, incoming damage x$DmgScale, port $Port" -ForegroundColor DarkGray
    & python -m terraria_rl.evaluate `
        --model $Model `
        --episodes $Episodes `
        --port $Port `
        --hp-scale $HpScale `
        --dmg-scale $DmgScale `
        --decision-ticks 2 `
        --max-episode-steps 9000 `
        --time-limit-ticks 9000 `
        --no-deterministic
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
