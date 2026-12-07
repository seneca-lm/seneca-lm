@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-rocm\Scripts\python.exe" (
    set "PY=.venv-rocm\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
) else (
    set "PY=python"
)
echo Starting SENECA Node Web UI (%PY%) ...
"%PY%" -m seneca.client.cli ui %*
pause
