@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONPATH=%ROOT%"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HOME=%ROOT%.cache\huggingface"
set "HF_HUB_CACHE=%ROOT%.cache\huggingface\hub"
set "TOKENIZERS_PARALLELISM=false"
set "OMP_NUM_THREADS=4"
set "NO_PROXY=localhost,127.0.0.1,::1"
if /i "%~1"=="bootstrap" goto bootstrap
if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo Run run.bat bootstrap first. Requires uv and Python 3.12.
    exit /b 1
)
"%ROOT%.venv\Scripts\python.exe" %*
exit /b %errorlevel%

:bootstrap
uv sync --directory "%ROOT%." --locked --inexact --python 3.12 --extra ui
exit /b %errorlevel%
