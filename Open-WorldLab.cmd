@echo off
setlocal
cd /d "%~dp0"
set "GODOT_EXE=%CD%\.tools\Godot_v4.8-stable_win64_console.exe"
set "PYTHON=.venv\Scripts\python.exe"
if exist ".tools\deploy\Scripts\python.exe" (
    set "PYTHON=.tools\deploy\Scripts\python.exe"
    set "PYTHONPATH=%CD%\.tools\p1-test;%CD%\.tools\deploy\Lib\site-packages;%CD%\.tools\lerobot\Lib\site-packages"
)
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "HF_HUB_OFFLINE=1"
set "YOLO_CONFIG_DIR=%CD%\work\yolo-settings"
"%PYTHON%" -u studio.py
if errorlevel 1 pause
