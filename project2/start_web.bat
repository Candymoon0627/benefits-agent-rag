@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "HF_HUB_OFFLINE=1"
set "NO_PROXY=localhost,127.0.0.1,%NO_PROXY%"
if not exist "web\node_modules\.bin\vite.cmd" (
    call npm.cmd --prefix web ci --ignore-scripts --no-audit --no-fund
    if errorlevel 1 exit /b 1
)
call npm.cmd --prefix web run build
if errorlevel 1 exit /b 1
call "%~dp0run.bat" -B -m uvicorn benefits.web:app --host 127.0.0.1 --port 8503 --no-proxy-headers
