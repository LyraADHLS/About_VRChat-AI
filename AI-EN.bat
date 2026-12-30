@echo off
setlocal
set "VRC_AI_LANG=en"
call "%~dp0AI.bat" %*
exit /b %errorlevel%
