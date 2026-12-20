@echo off
setlocal
cd /d "%~dp0"
if not exist "..\prototype_reference\engine\gradient.py" (
    echo Reference files are missing. See app\README.md.
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    call :make_venv
    if errorlevel 1 exit /b 1
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))"
if errorlevel 1 (
    echo app\.venv requires Python 3.12. See app\README.md.
    exit /b 1
)
".venv\Scripts\python.exe" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 exit /b 1
if not exist "..\prototype_reference\demo\metadata.json" exit /b 0
if not exist "..\prototype_reference\demo\patches.npz" exit /b 0
".venv\Scripts\python.exe" "..\prototype_reference\verify.py"
exit /b %errorlevel%

:make_venv
if exist "%LocalAppData%\Python\pythoncore-3.12-64\python.exe" (
    "%LocalAppData%\Python\pythoncore-3.12-64\python.exe" -m venv .venv
    if not errorlevel 1 exit /b 0
)
if exist "..\.venv312\Scripts\python.exe" (
    "..\.venv312\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
    if not errorlevel 1 (
        "..\.venv312\Scripts\python.exe" -m venv .venv
        if not errorlevel 1 exit /b 0
    )
)
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 (
    py -3.12 -m venv .venv
    if not errorlevel 1 exit /b 0
)
python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>nul
if not errorlevel 1 (
    python -m venv .venv
    if not errorlevel 1 exit /b 0
)
echo Python 3.12 was not found or could not create a virtual environment.
exit /b 1
