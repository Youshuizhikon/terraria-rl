# Profile switch for the RL training environment.
#
# The player's normal profile is a heavily modded Calamity setup. Calamity and
# Infernum rewrite Skeletron's AI, so training MUST run with a clean profile that
# only has TerrariaRLBridge enabled.
#
# DANGER: never load one of the existing Calamity worlds while this profile is
# active - the game would strip the Calamity tiles on save. A byte-faithful
# backup of the original enabled.json is kept in scripts/profile and restored on
# demand.
#
# Usage:
#   .\profile_switch.ps1 -Mode status
#   .\profile_switch.ps1 -Mode train
#   .\profile_switch.ps1 -Mode restore
#
# JSON is handled by Python on purpose: PowerShell's ConvertFrom-Json mangles
# bare arrays into {"value":..., "Count":...} wrappers.

param(
    [ValidateSet('status', 'train', 'restore')]
    [string]$Mode = 'status'
)

$ErrorActionPreference = 'Stop'

$modsDir   = Join-Path $env:USERPROFILE 'Documents\My Games\Terraria\tModLoader\Mods'
$enabled   = Join-Path $modsDir 'enabled.json'
$backupDir = Join-Path $PSScriptRoot 'profile'
$backup    = Join-Path $backupDir 'enabled.original.json'

if (-not (Test-Path $enabled)) {
    throw "enabled.json not found: $enabled"
}

$helper = Join-Path $env:TEMP 'rl_profile_switch.py'
@'
import json, sys, pathlib

mode, enabled_path, backup_dir = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
backup = backup_dir / "enabled.original.json"
backup_dir.mkdir(parents=True, exist_ok=True)

def load(p):
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and "value" in data:   # tolerate mangled wrapper
        data = data["value"]
    return [str(x) for x in data]

def dump(p, names):
    p.write_text(json.dumps(names, indent=2, ensure_ascii=False), encoding="utf-8")

if mode == "status":
    names = load(enabled_path)
    print("enabled.json: %d mods, TerrariaRLBridge=%s" % (len(names), "TerrariaRLBridge" in names))
    print("mode: %s" % ("TRAIN (clean)" if len(names) <= 2 and "TerrariaRLBridge" in names else "NORMAL (modded)"))
    print("backup: %s" % ("yes (%d mods)" % len(load(backup)) if backup.exists() else "NO - run -Mode train first"))

elif mode == "train":
    names = load(enabled_path)
    original = [n for n in names if n != "TerrariaRLBridge"]
    if backup.exists():
        print("backup already exists, keeping it (%d mods)" % len(load(backup)))
    else:
        if len(original) <= 1:
            sys.exit("refusing to overwrite the backup: current enabled.json already looks like the training profile")
        dump(backup, original)
        print("saved original profile (%d mods) to %s" % (len(original), backup))
    dump(enabled_path, ["TerrariaRLBridge"])
    print("switched to TRAINING profile (only TerrariaRLBridge)")

elif mode == "restore":
    if not backup.exists():
        sys.exit("no backup at %s - refusing to guess the original mod list" % backup)
    names = load(backup)
    dump(enabled_path, names)
    print("restored %d mods into enabled.json" % len(names))
'@ | Set-Content -Encoding UTF8 -Path $helper

& python $helper $Mode $enabled $backupDir
if ($LASTEXITCODE -ne 0) { throw "profile switch failed" }

if ($Mode -eq 'train') {
    Write-Host ""
    Write-Host "Restart tModLoader before playing. Do NOT open your Calamity worlds!" -ForegroundColor Red
    Write-Host "Restore later with: .\profile_switch.cmd restore" -ForegroundColor Yellow
}
if ($Mode -eq 'restore') {
    Write-Host "Restart tModLoader for the change to take effect." -ForegroundColor Green
}
