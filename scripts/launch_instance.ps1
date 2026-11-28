# Launch an EXTRA tModLoader instance whose bridge listens on a different port,
# for parallel training (two game windows feeding one trainer).
#
#   .\launch_instance.cmd                 # port 17556
#   .\launch_instance.cmd -Port 17557
#
# The mod reads TERRARIA_RL_PORT from the environment, so this instance will listen
# on -Port instead of the default 17555. Enter the *copied* world in that window
# (see world_copy.cmd) - never the same world as the main instance.

param(
    [int]$Port = 17556,
    [string]$GameDir = 'D:\Steam\steamapps\common\tModLoader'
)

$ErrorActionPreference = 'Stop'

$dotnet = Join-Path $GameDir 'dotnet\dotnet.exe'
if (-not (Test-Path $dotnet)) {
    Write-Host "dotnet not found at $dotnet (edit -GameDir)" -ForegroundColor Red
    exit 1
}

$inUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($inUse) {
    Write-Host "port $Port is already listening - pick another -Port" -ForegroundColor Red
    exit 1
}

$env:TERRARIA_RL_PORT = "$Port"
Write-Host "starting a second tModLoader with TERRARIA_RL_PORT=$Port" -ForegroundColor Green
Write-Host "  -> in that window: load the COPIED world (e.g. RLtraining2), not the main one" -ForegroundColor DarkGray
Start-Process -FilePath $dotnet -ArgumentList 'tModLoader.dll' -WorkingDirectory $GameDir
