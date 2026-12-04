@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (
    echo Python environment .venv312 was not found in this project folder.
    exit /b 1
)
".venv312\Scripts\python.exe" run_hmi_pilot.py --start 2023-02-15T00:00:00 --frames 3 --step-hours 24 --output results_hmi_screen_feb15
if errorlevel 1 exit /b 1
echo Review manifest.json for rejected frames before continuing.
echo Results: %CD%\results_hmi_screen_feb15
endlocal
