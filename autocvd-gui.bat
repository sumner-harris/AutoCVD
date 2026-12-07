@echo off
setlocal
cd /d "%~dp0"
set "PROJECT_PY=%~dp0.venv\Scripts\python.exe"

if exist "%PROJECT_PY%" (
    "%PROJECT_PY%" -m autocvd gui
) else (
    echo [LAUNCH ERROR] Missing project environment at "%PROJECT_PY%".
    echo Run "uv sync" from this repository root first.
    exit /b 1
)
