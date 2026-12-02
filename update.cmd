@echo off
setlocal
cd /d "%~dp0"
git pull --ff-only
if errorlevel 1 (
  echo Update failed. Keep your files and send the Git error message.
  pause
  exit /b 1
)
echo Code updated. Data and experiments were not run.
pause
