@echo off
rem Run once: makes a private Python environment and runs the checks.
rem Not needed if davinci-5mm-sim next to this folder is already set up.
cd /d "%~dp0"
set "PY=py -3"
where py >nul 2>nul || set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11) or sys.maxsize < 2**32)"
if errorlevel 1 (
  echo.
  echo Python 3.11 or newer, 64-bit, is needed. Get it from https://www.python.org/downloads/
  pause
  exit /b 1
)
%PY% -m venv .venv || goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt || goto :fail
echo.
echo Running the checks...
".venv\Scripts\python.exe" -m pytest -q || goto :fail
echo.
echo Setup finished. Double-click run_snake.bat to start.
pause
exit /b 0
:fail
echo.
echo Setup failed. The message above says why.
pause
exit /b 1
