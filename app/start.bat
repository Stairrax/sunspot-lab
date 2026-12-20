@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    exit /b 1
)
if not exist "..\prototype_reference\engine\gradient.py" (
    echo Reference files are missing. See app\README.md.
    exit /b 1
)
".venv\Scripts\python.exe" server.py --open %*
exit /b %errorlevel%
