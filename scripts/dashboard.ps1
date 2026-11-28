# Live training dashboard (browser). Reads <out>\progress.json + episodes.csv.
#
#   .\dashboard.cmd                # http://127.0.0.1:8787  (opens a browser)
#   .\dashboard.cmd -NoOpen        # just serve
#   .\dashboard.cmd -Port 9000 -Out ..\checkpoints\_live_smoke
#
# Any dashboard already running on the same port is stopped first: on Windows a
# second bind can silently steal requests and show stale data.

param(
    [int]$Port = 8787,
    [string]$Out = '',
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$pyRoot = Join-Path $root 'python'

# Kill stale dashboard processes (never touches the trainer).
Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'terraria_rl\.dashboard' } |
    ForEach-Object {
        Write-Host "stopping old dashboard (pid $($_.ProcessId))" -ForegroundColor DarkGray
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
Start-Sleep -Milliseconds 500

Push-Location $pyRoot
try {
    $cli = @('-m', 'terraria_rl.dashboard', '--port', "$Port")
    if ($Out -ne '') { $cli += @('--out', $Out) }
    if (-not $NoOpen) { $cli += '--open' }

    Write-Host "python $($cli -join ' ')" -ForegroundColor DarkGray
    & python @cli
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
