@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
chcp 65001 >nul
".tools\deploy\Scripts\python.exe" -B tools\check.py %*
set result=%errorlevel%
if not defined WORLDLAB_AGENT pause
exit /b %result%
