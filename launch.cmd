@echo off
setlocal
cd /d "%~dp0"
if exist ".runtime\PySide6" set "PYTHONPATH=%~dp0.runtime;%PYTHONPATH%"
if not exist ".venv\Scripts\python.exe" (
    echo Set up the Python 3.12 environment as described in README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m pdff_app %*
if errorlevel 1 (
    pause
    exit /b 1
)
