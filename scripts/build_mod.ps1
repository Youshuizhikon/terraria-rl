# Build the TerrariaRLBridge tModLoader mod.
#
# Requires a .NET 8 SDK. A user-local one is installed by setup_dotnet.ps1 at
#   %LOCALAPPDATA%\Microsoft\dotnet
# and is put on PATH for this script only, so the machine environment is not
# modified.
#
# The tModLoader build target packages the .tmod and drops it straight into
#   %USERPROFILE%\Documents\My Games\Terraria\tModLoader\Mods
# tModLoader refuses to do that while the game is running, so close the game
# first (or use -CompileOnly to just type-check the C#).
#
# Usage:
#   .\build_mod.cmd
#   .\build_mod.cmd -CompileOnly

param(
    [string]$Configuration = 'Release',
    [switch]$CompileOnly
)

$ErrorActionPreference = 'Stop'

$root   = Split-Path -Parent $PSScriptRoot
$proj   = Join-Path $root 'ModSrc\TerrariaRLBridge\TerrariaRLBridge.csproj'
$dotnet = Join-Path $env:LOCALAPPDATA 'Microsoft\dotnet\dotnet.exe'
$enabledFile = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Mods\enabled.json'

if (-not (Test-Path $dotnet)) {
    throw "dotnet not found at $dotnet - run .\setup_dotnet.cmd first."
}

$env:PATH = "$(Split-Path $dotnet);" + $env:PATH
$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:DOTNET_NOLOGO = '1'

# This tModLoader build runs as `dotnet.exe tModLoader.dll`.
$tmlProc = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match 'tModLoader|Terraria') -or ($_.CommandLine -match 'tModLoader\.dll')
}

if ($CompileOnly) {
    Write-Host "Type-checking $proj (no packaging)..." -ForegroundColor Cyan
    & $dotnet build $proj -c $Configuration -t:Compile -v minimal --nologo
    if ($LASTEXITCODE -ne 0) { throw "compile failed (exit $LASTEXITCODE)" }
    Write-Host "Compile OK." -ForegroundColor Green
    exit 0
}

if ($tmlProc) {
    Write-Host ""
    Write-Host "tModLoader is running (pid $(($tmlProc | ForEach-Object { $_.ProcessId }) -join ','))." -ForegroundColor Yellow
    Write-Host "It will refuse to package the mod while running. Close the game completely," -ForegroundColor Yellow
    Write-Host "then re-run this script. (To only type-check the C#, use -CompileOnly.)" -ForegroundColor Yellow
    throw "tModLoader is running - close it first"
}

# The tModLoader build target appends the mod to enabled.json as a side effect.
# Snapshot it and restore it afterwards so building never silently changes which
# profile the player is in (train vs. normal).
$enabledBefore = $null
if (Test-Path $enabledFile) {
    $enabledBefore = [System.IO.File]::ReadAllBytes($enabledFile)
}

Write-Host "Building $proj ($Configuration)..." -ForegroundColor Cyan
& $dotnet build $proj -c $Configuration -v minimal --nologo
$buildExit = $LASTEXITCODE

if ($null -ne $enabledBefore) {
    [System.IO.File]::WriteAllBytes($enabledFile, $enabledBefore)
}

if ($buildExit -ne 0) {
    throw "mod build failed (exit $buildExit)"
}

$tmod = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Mods\TerrariaRLBridge.tmod'
if (-not (Test-Path $tmod)) {
    throw "build reported success but $tmod is missing"
}

$info = Get-Item $tmod
Write-Host ""
Write-Host "OK: $($info.FullName)  ($($info.Length) bytes, $($info.LastWriteTime))" -ForegroundColor Green
Write-Host "Restart tModLoader to pick up the new build."
