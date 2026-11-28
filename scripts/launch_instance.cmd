@echo off
rem Runs the sibling PowerShell script regardless of ExecutionPolicy.
setlocal
where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_instance.ps1" %*
) else (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_instance.ps1" %*
)
exit /b %ERRORLEVEL%
