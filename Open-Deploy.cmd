@echo off
setlocal
cd /d "%~dp0"
if not exist ".tools\deploy\Scripts\python.exe" (
    echo Please follow the Model Deployment setup in README.md
    pause
    exit /b 1
)
if exist ".tools\Godot_v4.8-stable_win64_console.exe" set "GODOT_EXE=%CD%\.tools\Godot_v4.8-stable_win64_console.exe"
".tools\deploy\Scripts\python.exe" -u build_mode.py %*
if errorlevel 1 pause
