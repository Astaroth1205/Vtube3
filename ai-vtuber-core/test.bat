@echo off
chcp 65001 >nul
title AI-VTuber Core - Phase 2 Tests

echo ╔══════════════════════════════════════════════════════════════╗
echo ║                 AI-VTUBER CORE - TESTS                       ║
echo ║              Phase 2: Pipeline Tests                         ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

REM Check if virtual environment exists
if not exist ".venv\Scripts\activate.bat" (
    echo [INFO] Virtual environment not found. Creating...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo [INFO] Virtual environment created successfully
)

echo [INFO] Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if dependencies are installed - use python -c to check
python -c "import pydantic" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing dependencies...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Failed to install dependencies
        pause
        exit /b 1
    )
)

echo.
echo [INFO] Running Phase 2 tests...
echo.

python -u scripts\test_phase1.py

echo.
echo [INFO] Tests completed. Press any key to close...
pause >nul