@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

set "PY=python"
if exist "config.local.toml" if exist "C:\ProgramData\miniconda3\python.exe" set "PY=C:\ProgramData\miniconda3\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 (
  echo Please install Python 3.11+ and add it to PATH.
  pause
  exit /b 1
)

"%PY%" -c "import psutil" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install psutil
  if errorlevel 1 exit /b 1
)
"%PY%" -c "from aiplayer.config import load_config; import sys; sys.exit(0 if load_config().vision.enabled else 2)"
if errorlevel 2 goto vision_ready
if errorlevel 1 goto vision_setup_failed
"%PY%" -c "import PIL, win32gui, imageio_ffmpeg, windows_capture" >nul 2>&1
if not errorlevel 1 goto vision_ready
echo Installing vision capture dependencies...
"%PY%" -m pip install -r requirements-vision.txt
if errorlevel 1 goto vision_setup_failed
goto vision_ready

:vision_setup_failed
echo Vision capture setup failed.
pause
exit /b 1

:vision_ready
"%PY%" -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('aiohttp') is None)" >nul 2>&1
if errorlevel 1 (
  "%PY%" -m pip install -r requirements-tts.txt
  if errorlevel 1 exit /b 1
)
"%PY%" -c "from aiplayer.config import load_config; import sys; t=load_config().tts; sys.exit(0 if t.enabled and t.provider.lower()=='gpt-sovits' and t.base_url.rstrip('/')=='http://127.0.0.1:9880' else 2)"
if errorlevel 2 goto api_ready
if errorlevel 1 exit /b 1
curl.exe -s -o NUL --max-time 2 http://127.0.0.1:9880/
if not errorlevel 1 goto api_ready

echo Starting GPT-SoVITS API...
start "GPT-SoVITS API" /min "%ComSpec%" /c call GPTSoVITSAPI.bat
set /a API_WAIT=0

:wait_api
ping -n 2 127.0.0.1 >nul
curl.exe -s -o NUL --max-time 2 http://127.0.0.1:9880/
if not errorlevel 1 goto api_ready
set /a API_WAIT+=1
if %API_WAIT% lss 45 goto wait_api

echo GPT-SoVITS API did not become ready within 45 seconds.
echo Check the minimized API window for the error.
pause
exit /b 1

:api_ready
"%PY%" -m aiplayer --chat --dry-run --local-tts %*
if errorlevel 1 pause
