@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please follow README.md to set up Python 3.11 and Godot 4.8.
    pause
    exit /b 1
)
if exist ".tools\Godot_v4.8-stable_win64_console.exe" set "GODOT_EXE=%CD%\.tools\Godot_v4.8-stable_win64_console.exe"
".venv\Scripts\python.exe" -u physical_mode.py %*
if errorlevel 1 (
    pause
    exit /b 1
)
