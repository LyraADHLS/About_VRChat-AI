@echo off
setlocal
set "VRC_AI_LANG=en"
call "%~dp0VRChat.bat" %*
exit /b %errorlevel%
