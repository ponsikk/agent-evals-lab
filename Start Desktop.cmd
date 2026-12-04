@echo off
setlocal
pushd "%~dp0"
if exist "dist\AgentEvalsLab.exe" (
  start "" "dist\AgentEvalsLab.exe"
  popd
  exit /b 0
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0desktop\start.ps1"
if errorlevel 1 pause
popd
