@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv --clear .venv 2>nul
    if errorlevel 1 python -m venv --clear .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Could not create the project virtual environment. Install Python 3 and try again.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import flask, requests" >nul 2>nul
if errorlevel 1 (
    echo Setting up Model Harbor dependencies...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency setup failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
