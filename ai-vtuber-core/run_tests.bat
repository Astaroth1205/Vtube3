@echo off
chcp 65001 >nul
title AI-VTuber Core - Test Runner

echo ╔══════════════════════════════════════════════════════════════╗
echo ║                 AI-VTUBER CORE - TEST RUNNER                 ║
echo ╚══════════════════════════════════════════════════════════════╝
echo.

REM Set environment variables for clean output
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_PROGRESS_BARS=1
set TQDM_DISABLE=1
set TOKENIZERS_PARALLELISM=false
set PYTHONIOENCODING=utf-8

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

echo [INFO] Installing/updating dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo [INFO] Verifying CUDA support...
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

echo.
echo [INFO] Running tests with timeout and output capture...
echo.

REM Run tests with timeout and capture output
python -u scripts\run_tests.py 2>&1 | tee test_output.log

echo.
echo [INFO] Tests completed. Check test_output.log for full output.
echo.
pause