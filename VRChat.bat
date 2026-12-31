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
if not exist "tools\ProcessAudioCapture\publish\process-audio-capture.exe" (
  echo Process audio helper missing. Use the Windows dual ZIP or run tools\build_process_audio.ps1 first.
  pause
  exit /b 1
)
if /i "%~1"=="--setup" (
  if not exist ".venv\Scripts\python.exe" (
    "%PY%" -m venv .venv
    if errorlevel 1 goto stt_setup_failed
  )
  set "PY=.venv\Scripts\python.exe"
)

set "STT_MODEL=.local\stt\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\model.int8.onnx"
set "STT_TOKENS=.local\stt\sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17\tokens.txt"
"%PY%" -c "import sherpa_onnx, opencc, soundcard, psutil, scipy, numpy" >nul 2>&1
if errorlevel 1 (
  echo Installing STT dependencies...
  "%PY%" -m pip install -r requirements-stt.txt
  if errorlevel 1 goto stt_setup_failed
)
if /i not "%~1"=="--setup" if exist "%STT_MODEL%" if exist "%STT_TOKENS%" goto stt_ready
echo Checking speech models...
"%PY%" tools\setup_sensevoice.py
if errorlevel 1 goto stt_setup_failed
goto stt_ready

:stt_setup_failed
echo SenseVoice STT setup failed.
pause
exit /b 1

:stt_ready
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
if /i "%~1"=="--setup" (
  if not exist "secret.toml" (
    copy /b "secret.example.toml" "secret.toml" >nul
    if errorlevel 1 exit /b 1
  )
  echo Dual audio setup complete. Configure secret.toml and Voicemeeter before starting VRChat.
  exit /b 0
)
if /i "%~1"=="--dual" (
  "%PY%" -c "from aiplayer.config import load_config; import sys; sys.exit(0 if load_config().llm.api_key else 1)"
  if errorlevel 1 (
    echo Check config and the language model key in secret.toml before launching both clients.
    exit /b 1
  )
)
set "VOICEMEETER=C:\Program Files (x86)\VB\Voicemeeter\voicemeeterpro.exe"
if not exist "%VOICEMEETER%" set "VOICEMEETER=C:\Program Files (x86)\VB\Voicemeeter\voicemeeterpro_x64.exe"
tasklist /FI "IMAGENAME eq voicemeeterpro.exe" 2>nul | find /I "voicemeeterpro.exe" >nul
if not errorlevel 1 goto voicemeeter_ready
tasklist /FI "IMAGENAME eq voicemeeterpro_x64.exe" 2>nul | find /I "voicemeeterpro_x64.exe" >nul
if not errorlevel 1 goto voicemeeter_ready

if not exist "%VOICEMEETER%" goto voicemeeter_missing
start "VoiceMeeter Banana" /min "%VOICEMEETER%"
ping -n 4 127.0.0.1 >nul
goto voicemeeter_ready

:voicemeeter_missing
echo VoiceMeeter Banana was not found:
echo "%VOICEMEETER%"
pause
exit /b 1

:voicemeeter_ready
set "VRC_AI_STARTING_TTS="
"%PY%" -c "from aiplayer.config import load_config; import sys; t=load_config().tts; sys.exit(0 if t.enabled and t.provider.lower()=='gpt-sovits' and t.base_url.rstrip('/')=='http://127.0.0.1:9880' else 2)"
if errorlevel 2 goto api_ready
if errorlevel 1 exit /b 1
curl.exe -s -o NUL --max-time 2 http://127.0.0.1:9880/
if not errorlevel 1 goto api_ready

echo Starting GPT-SoVITS API...
start "GPT-SoVITS API" /min "%ComSpec%" /c call GPTSoVITSAPI.bat
set "VRC_AI_STARTING_TTS=http://127.0.0.1:9880"
echo AI can start now. The first voice request will wait for the local API.

:api_ready
if /i "%~1"=="--dual" (
  "%PY%" tools\vrchat_audio_setup.py "%~2"
  if errorlevel 1 exit /b 1
)
set "BAI_VRCHAT_AVATAR_PROFILE="
if exist ".local\vrchat-avatar-profile.txt" set /p "BAI_VRCHAT_AVATAR_PROFILE=" < ".local\vrchat-avatar-profile.txt"
if /i "%~1"=="--dual" goto start_dual
"%PY%" -m aiplayer --chat --game-events %*
if errorlevel 1 pause
exit /b

:start_dual
"%PY%" -m aiplayer --chat --game-events
if errorlevel 1 pause
