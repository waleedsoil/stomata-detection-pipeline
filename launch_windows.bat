@echo off
setlocal
cd /d "%~dp0"

echo ==================================================
echo   Stomata Studio -- Windows Launcher
echo ==================================================

where py >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo [Error] Python 3 was not found. Install Python 3.9+ from python.org and check "Add Python to PATH".
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo [Setup] Creating virtual environment ^(.venv^)...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [Error] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

python -c "import streamlit, ultralytics" >nul 2>&1
if errorlevel 1 (
    echo [Setup] Installing required packages from requirements.txt ^(first run only^)...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [Error] Package installation failed.
        pause
        exit /b 1
    )
)

echo [Launch] Starting Stomata Studio in your browser...
streamlit run app.py
pause
