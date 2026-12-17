@echo off
cd /d "%~dp0"
set "PYEXE=.venv\Scripts\python.exe"
rem Both simulators need the same packages, so use the other one's if this has none
if not exist "%PYEXE%" set "PYEXE=..\davinci-5mm-sim\.venv\Scripts\python.exe"
if not exist "%PYEXE%" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
"%PYEXE%" -m snake --contact %*
if errorlevel 1 pause
