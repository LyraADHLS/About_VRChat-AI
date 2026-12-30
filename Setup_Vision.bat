@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PY=C:\ProgramData\miniconda3\python.exe"
if not exist "%PY%" set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "VISION_DIR=%CD%\.local\vision"
set "OLLAMA_DIR=%VISION_DIR%\ollama"
set "OLLAMA=%OLLAMA_DIR%\app\ollama.exe"
set "OLLAMA_MODELS=%VISION_DIR%\models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "PACKAGE=%OLLAMA_DIR%\ollama-windows-amd64.zip"

if not exist "%VISION_DIR%" mkdir "%VISION_DIR%"
if not exist "%OLLAMA_DIR%" mkdir "%OLLAMA_DIR%"
if not exist "%OLLAMA_MODELS%" mkdir "%OLLAMA_MODELS%"

"%PY%" -c "import PIL, win32gui, imageio_ffmpeg, requests, windows_capture" >nul 2>&1
if errorlevel 1 (
  echo Installing vision dependencies...
  "%PY%" -m pip install -r requirements-vision.txt
  if errorlevel 1 goto failed
)

if not exist "%OLLAMA%" (
  if not exist "%PACKAGE%" (
    echo Downloading portable Ollama runtime...
    "%PY%" tools\multipart_download.py "https://github.com/ollama/ollama/releases/download/v0.40.16/ollama-windows-amd64.zip" "%PACKAGE%" --workers 8
    if errorlevel 1 goto failed
  )
  echo Extracting Ollama runtime...
  powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%PACKAGE%' -DestinationPath '%OLLAMA_DIR%\app' -Force"
  if errorlevel 1 goto failed
  del /q "%PACKAGE%" >nul 2>&1
)

echo Starting local vision service...
start "Qwen Vision" /min "%ComSpec%" /c call "%CD%\Vision.bat"
set /a WAIT_COUNT=0
:wait_server
ping -n 2 127.0.0.1 >nul
curl.exe -s -o NUL --max-time 2 http://127.0.0.1:11434/api/version
if not errorlevel 1 goto server_ready
set /a WAIT_COUNT+=1
if %WAIT_COUNT% lss 20 goto wait_server
goto failed

:server_ready
echo Downloading Qwen2.5-VL 3B model. This may take several minutes...
"%OLLAMA%" pull qwen2.5vl:3b
if errorlevel 1 goto failed
echo Vision setup complete.
exit /b 0

:failed
echo Vision setup failed.
pause
exit /b 1
