# Verify the live game bridge without training: connect to the mod, run one
# scripted episode with random actions and print every observation field.
#
# Use this first when something feels wrong: it exercises the exact same code
# path as training, but in a few seconds.

param(
    [int]$Episodes = 1,
    [int]$Steps = 200,
    [int]$Port = 17555,
    [double]$HpScale = 0.2
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$pyRoot = Join-Path $root 'python'

Push-Location $pyRoot
try {
    $cli = @(
        '-m', 'terraria_rl.check_game',
        '--port', "$Port",
        '--episodes', "$Episodes",
        '--steps', "$Steps",
        '--hp-scale', "$HpScale"
    )

    Write-Host "python $($cli -join ' ')" -ForegroundColor DarkGray
    & python @cli
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host ""
        Write-Host "game check failed (exit $code) - see the [FAIL] lines above and the mod log:" -ForegroundColor Red
        Write-Host "  %USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log" -ForegroundColor Red
    }
    exit $code
}
finally {
    Pop-Location
}
