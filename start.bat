@echo off
chcp 65001 >nul
cd /d "%~dp0"
python -c "import sys" >nul 2>nul
if errorlevel 1 (
    echo Python 3.11+ не найден. Установите с https://www.python.org/downloads/ ^(галочка "Add python.exe to PATH"^).
    pause
    exit /b 1
)
python run.py
if errorlevel 1 pause
