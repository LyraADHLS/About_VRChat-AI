@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "OLLAMA=%CD%\.local\vision\ollama\app\ollama.exe"
set "OLLAMA_MODELS=%CD%\.local\vision\models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "OLLAMA_IGPU_ENABLE=1"
set "OLLAMA_VULKAN=1"
set "OLLAMA_NUM_PARALLEL=1"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_CONTEXT_LENGTH=8192"
set "OLLAMA_KEEP_ALIVE=-1"
set "OLLAMA_NO_CLOUD=1"

if not exist "%OLLAMA%" (
  echo Local vision runtime is missing.
  echo Run Setup_Vision.bat first.
  exit /b 1
)

curl.exe -s -o NUL --max-time 2 http://127.0.0.1:11434/api/version
if not errorlevel 1 exit /b 0

"%OLLAMA%" serve
