@echo off
setlocal
cd /d "%~dp0"
set "DEMO_PY=%LOCALAPPDATA%\C45Food\venv\Scripts\python.exe"
if not exist "%DEMO_PY%" (
  echo Chua co moi truong Python. Xem README.md de cai dat.
  pause
  exit /b 1
)
"%DEMO_PY%" -m jupyterlab notebooks/00_Full_Project_Demo.ipynb
endlocal
