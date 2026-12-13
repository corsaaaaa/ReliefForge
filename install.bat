@echo off
setlocal
cd /d "%~dp0"
if not defined RELIEFFORGE_HOME set "RELIEFFORGE_HOME=C:\ReliefForge"
set "PY=%RELIEFFORGE_HOME%\runtime\Scripts\python.exe"
echo Model weights: 1.96 GB including TripoSR. Allow 20-25 GB free including CUDA and temporary files.
if not exist "%PY%" (
  py -3.12 -m venv "%RELIEFFORGE_HOME%\runtime" || py -3.11 -m venv "%RELIEFFORGE_HOME%\runtime" || goto fail
)
"%PY%" -m pip install -U pip typing_extensions "setuptools<82" || goto fail
"%PY%" -m pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -m pip check || goto fail
"%PY%" -m backend.download || goto fail
call npm --prefix frontend ci --no-audit --no-fund || goto fail
call npm --prefix frontend run build || goto fail
echo Ready. Run start.bat.
exit /b 0
:fail
echo Installation failed. Check the messages above.
pause
exit /b 1
