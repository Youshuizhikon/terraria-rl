# Evaluate a trained checkpoint.
#
# Examples:
#   .\eval.ps1 -Model ..\checkpoints\ppo_final.zip
#   .\eval.ps1 -Model ..\checkpoints\ppo_final.zip -Mock -Episodes 20

param(
    [Parameter(Mandatory = $true)]
    [string]$Model,
    [int]$Episodes = 10,
    [double]$HpScale = 1.0,
    [switch]$Mock,
    [int]$Port = 17555
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$pyRoot = Join-Path $root 'python'

Push-Location $pyRoot
try {
    $cli = @(
        '-m', 'terraria_rl.evaluate',
        '--model', $Model,
        '--episodes', "$Episodes",
        '--hp-scale', "$HpScale",
        '--port', "$Port"
    )
    if ($Mock) { $cli += '--mock' }

    Write-Host "python $($cli -join ' ')" -ForegroundColor DarkGray
    & python @cli
    if ($LASTEXITCODE -ne 0) {
        throw "evaluation exited with code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
