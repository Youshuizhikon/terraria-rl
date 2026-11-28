# Install a user-local .NET 8 SDK (no admin rights, no system PATH changes).
# Safe to re-run; skips the download when the SDK is already present.

$ErrorActionPreference = 'Stop'

$dotnetDir = Join-Path $env:LOCALAPPDATA 'Microsoft\dotnet'
$dotnetExe = Join-Path $dotnetDir 'dotnet.exe'

if ((Test-Path $dotnetExe)) {
    $sdks = & $dotnetExe --list-sdks 2>$null
    if ($sdks -match '^8\.') {
        Write-Host "dotnet 8 SDK already installed:" -ForegroundColor Green
        $sdks
        exit 0
    }
}

Write-Host "Installing .NET 8 SDK into $dotnetDir ..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $dotnetDir | Out-Null
$installer = Join-Path $env:TEMP 'dotnet-install.ps1'
Invoke-WebRequest -Uri 'https://dot.net/v1/dotnet-install.ps1' -OutFile $installer -UseBasicParsing
& $installer -Channel 8.0 -InstallDir $dotnetDir -NoPath

Write-Host ""
& $dotnetExe --list-sdks
Write-Host "Done." -ForegroundColor Green
