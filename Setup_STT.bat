@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

set "PY=C:\ProgramData\miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" -m pip install -r requirements-stt.txt
if errorlevel 1 goto failed

"%PY%" tools\setup_sensevoice.py
if errorlevel 1 goto failed

echo STT setup complete.
exit /b 0

:failed
echo STT setup failed.
pause
exit /b 1
