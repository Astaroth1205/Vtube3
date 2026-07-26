@echo off
chcp 65001 >nul
title AI-VTuber Core - Phase 2 Prototype

echo ╔══════════════════════════════════════════════════════════════╗
echo ║                    AI-VTUBER CORE v0.1                       ║
echo ║              Phase 2: Graphiti Memory                        ║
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
echo [INFO] Starting AI-VTuber Core...
echo [INFO] Press Ctrl+C to stop
echo.

python -u main.py

echo.
echo [INFO] Process ended. Press any key to close...
pause >nul