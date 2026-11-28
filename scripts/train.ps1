# Train the PPO policy.
#
# Default mode talks to the real tModLoader mod on 127.0.0.1:17555, so the game
# must be running with the training world loaded (see docs/SETUP.md).
# Pass -Mock to train against the built-in simulator instead (no game needed).
#
# Examples:
#   .\train.ps1                                  # real game, 60k steps
#   .\train.ps1 -Steps 200000 -Curriculum        # longer run with HP ramp
#   .\train.ps1 -Mock -Steps 60000               # offline smoke run

param(
    [int]$Steps = 60000,
    [double]$HpScale = 1.0,
    [switch]$Curriculum,
    [int]$Port = 17555,
    [int]$Envs = 1,
    [string]$Ports = '',
    [string]$Resume = '',
    [string]$WarmStart = '',
    [int]$OldObsDim = 76,
    [switch]$Mock,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$pyRoot = Join-Path $root 'python'
$out = Join-Path $root 'checkpoints'

Push-Location $pyRoot
try {
    $cli = @(
        '-m', 'terraria_rl.train_ppo',
        '--steps', "$Steps",
        '--hp-scale', "$HpScale",
        '--port', "$Port",
        '--seed', "$Seed",
        '--out', $out
    )
    if ($Curriculum) { $cli += '--curriculum' }
    if ($Mock) { $cli += '--mock' }
    if ($Envs -gt 1) { $cli += @('--envs', "$Envs") }
    if ($Ports -ne '') { $cli += @('--ports', $Ports) }
    if ($Resume -ne '') { $cli += @('--resume', $Resume) }
    if ($WarmStart -ne '') { $cli += @('--warm-start', $WarmStart, '--old-obs-dim', "$OldObsDim") }

    Write-Host "python $($cli -join ' ')" -ForegroundColor DarkGray
    & python @cli
    if ($LASTEXITCODE -ne 0) {
        throw "training exited with code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
