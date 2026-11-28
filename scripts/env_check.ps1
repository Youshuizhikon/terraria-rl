# Environment check: is everything the training loop needs actually in place?
# Run this BEFORE starting a training session.
#
#   scripts\env_check.cmd
#   (or: powershell -ExecutionPolicy Bypass -File .\scripts\env_check.ps1)

$ErrorActionPreference = 'Continue'

$root    = Split-Path -Parent $PSScriptRoot
$modsDir = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Mods'
$log     = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log'
$script:ok = 0
$script:bad = 0

function Check($name, $cond, $detail) {
    if ($cond) {
        Write-Host ("  [ OK ] {0,-34} {1}" -f $name, $detail) -ForegroundColor Green
        $script:ok++
    } else {
        Write-Host ("  [FAIL] {0,-34} {1}" -f $name, $detail) -ForegroundColor Red
        $script:bad++
    }
}

Write-Host "=== Terraria RL Bridge environment ===" -ForegroundColor Cyan

# ---- toolchain -------------------------------------------------------------
$dotnet = Join-Path $env:LOCALAPPDATA 'Microsoft\dotnet\dotnet.exe'
Check 'dotnet SDK (user-local)' (Test-Path $dotnet) ($(if (Test-Path $dotnet) { $dotnet } else { 'run setup_dotnet.cmd' }))

$py = Get-Command python -ErrorAction SilentlyContinue
Check 'python' ($null -ne $py) ($(if ($py) { $py.Source } else { 'not on PATH' }))

if ($py) {
    & python -c "import torch; print(torch.__version__)" 2>$null | Out-Null
    Check 'torch' ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { (& python -c "import torch; print(torch.__version__)") } else { 'pip install -r python\requirements.txt' })

    & python -c "import stable_baselines3; print(stable_baselines3.__version__)" 2>$null | Out-Null
    Check 'stable-baselines3' ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { (& python -c "import stable_baselines3; print(stable_baselines3.__version__)") } else { 'pip install -r python\requirements.txt' })

    & python -c "import gymnasium; print(gymnasium.__version__)" 2>$null | Out-Null
    Check 'gymnasium' ($LASTEXITCODE -eq 0) $(if ($LASTEXITCODE -eq 0) { (& python -c "import gymnasium; print(gymnasium.__version__)") } else { 'pip install -r python\requirements.txt' })
}

# ---- mod -------------------------------------------------------------------
$tmod = Join-Path $modsDir 'TerrariaRLBridge.tmod'
Check 'mod built (.tmod)' (Test-Path $tmod) ($(if (Test-Path $tmod) { (Get-Item $tmod).LastWriteTime } else { 'run build_mod.cmd' }))

$enabledFile = Join-Path $modsDir 'enabled.json'
if (Test-Path $enabledFile) {
    # Python does the JSON: PowerShell 5.1's ConvertFrom-Json wraps bare arrays.
    $probe = & python -c "import json,sys; d=json.load(open(sys.argv[1],encoding='utf-8-sig')); print(len(d)); print(1 if 'TerrariaRLBridge' in d else 0)" $enabledFile 2>$null
    if ($LASTEXITCODE -eq 0 -and $probe) {
        $lines = @($probe)
        $count = [int]$lines[0]
        $hasMod = ([int]$lines[1]) -eq 1
        $isTrain = ($count -le 2) -and $hasMod
        $detail = "$count mods enabled"
        if (-not $isTrain) { $detail = $detail + ' - run profile_switch.cmd train' }
        Check 'clean training profile' $isTrain $detail
    }
}

# ---- live game -------------------------------------------------------------
# NOTE: this tModLoader build runs as `dotnet.exe tModLoader.dll`, so matching on
# the process name alone gives a false negative.
$tmlProc = $null
try {
    $tmlProc = Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -match 'tModLoader|Terraria') -or
        ($_.CommandLine -match 'tModLoader\.dll')
    }
} catch {
    $tmlProc = $null
}
Check 'tModLoader running' ($null -ne $tmlProc) ($(if ($tmlProc) { 'pid ' + (($tmlProc | ForEach-Object { $_.ProcessId }) -join ',') } else { 'launch the game and load the training world' }))

$listening = $null
try {
    $listening = Get-NetTCPConnection -LocalPort 17555 -State Listen -ErrorAction SilentlyContinue
} catch {
    $listening = $null
}
Check 'bridge port 17555' ($null -ne $listening) ($(if ($listening) { 'listening (world is loaded)' } else { 'not listening - load a world' }))

if (Test-Path $log) {
    Write-Host ""
    Write-Host "--- last 25 lines of mod log ---" -ForegroundColor Cyan
    Get-Content $log -Tail 25
}

Write-Host ""
if ($script:bad -eq 0) {
    Write-Host "ALL CHECKS PASSED ($script:ok)" -ForegroundColor Green
} else {
    Write-Host "$script:bad CHECK(S) FAILED, $script:ok passed" -ForegroundColor Red
    exit 1
}
