@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "ROOT=%CD%\.local\GPT-SoVITS"
set "APP=%ROOT%\portable\GPT-SoVITS-v3lora-20250228"
set "MPLCONFIGDIR=%ROOT%\cache\matplotlib"
set "HF_HOME=%ROOT%\cache\huggingface"
set "TRANSFORMERS_CACHE=%ROOT%\cache\transformers"
set "GRADIO_TEMP_DIR=%ROOT%\temp\gradio"
set "TEMP=%ROOT%\temp"
set "TMP=%ROOT%\temp"
set "PYTHONIOENCODING=utf-8"

if not exist "%ROOT%\temp" mkdir "%ROOT%\temp"
if not exist "%ROOT%\temp\gradio" mkdir "%ROOT%\temp\gradio"
if not exist "%ROOT%\cache\matplotlib" mkdir "%ROOT%\cache\matplotlib"
if not exist "%ROOT%\cache\huggingface" mkdir "%ROOT%\cache\huggingface"
if not exist "%ROOT%\cache\transformers" mkdir "%ROOT%\cache\transformers"

curl.exe -sS -o NUL --max-time 2 http://127.0.0.1:9874/ >nul 2>&1
if not errorlevel 1 (
    echo GPT-SoVITS is already running.
    start "" "http://127.0.0.1:9874"
    exit /b 0
)

if not exist "%APP%\runtime\python.exe" (
    echo GPT-SoVITS runtime is missing:
    echo   %APP%\runtime\python.exe
    pause
    exit /b 1
)

cd /d "%APP%"
"%APP%\runtime\python.exe" webui.py zh_CN
pause
