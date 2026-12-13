@echo off
setlocal
cd /d "%~dp0"
if not defined RELIEFFORGE_HOME set "RELIEFFORGE_HOME=C:\ReliefForge"
set "PY=%RELIEFFORGE_HOME%\runtime\Scripts\python.exe"
if not exist "%PY%" goto setup
if not exist "frontend\dist\index.html" goto setup
goto run
:setup
call install.bat || exit /b 1
:run
set "PYTHONUTF8=1"
"%PY%" -m backend.launch
if errorlevel 1 pause
