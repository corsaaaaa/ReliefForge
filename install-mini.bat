@echo off
setlocal
cd /d "%~dp0"
if not defined RELIEFFORGE_HOME set "RELIEFFORGE_HOME=C:\ReliefForge"
echo Optional Tencent Hunyuan3D-2 Mini. 3.82 GB weights; allow 8 GB for download.
echo License excludes EU, UK and South Korea. Read terms and acceptable use policy:
echo https://huggingface.co/tencent/Hunyuan3D-2mini/blob/main/LICENSE
choice /C YN /M "Are you in an eligible territory and do you accept these terms"
if errorlevel 2 exit /b 1
"%RELIEFFORGE_HOME%\runtime\Scripts\python.exe" -m backend.download_mini
if errorlevel 1 pause
