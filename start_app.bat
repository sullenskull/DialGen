@echo off
setlocal
cd /d "%~dp0"
call "venv\Scripts\activate.bat" || goto :failed
set "PYTHONUTF8=1"
set "GRADIO_ANALYTICS_ENABLED=False"
set "HF_HUB_OFFLINE=1"
echo DialGen - ComfyUI 127.0.0.1:8188 / Studio http://127.0.0.1:7860
python -Bu -W ignore::DeprecationWarning app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Echec du demarrage. Consultez output\temp\studio\comfy.log et la console.
pause
exit /b 1
