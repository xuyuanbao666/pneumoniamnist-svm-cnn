@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" demo.py %*
) else (
  python demo.py %*
)
if errorlevel 1 pause
