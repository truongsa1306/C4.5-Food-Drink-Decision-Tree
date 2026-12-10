@echo off
setlocal
cd /d "%~dp0"
set "DEMO_PY=%LOCALAPPDATA%\C45Food\venv\Scripts\python.exe"
if not exist "%DEMO_PY%" (
  echo Chua co moi truong Python cho demo. Xem muc Mo va chay trong README.md.
  pause
  exit /b 1
)
"%DEMO_PY%" -m jupyterlab notebooks/04_C45_Live_Demo.ipynb
endlocal
