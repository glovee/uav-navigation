@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
python -c "import sys; assert sys.version_info >= (3,10)" || goto fail
if not exist ".venv\Scripts\python.exe" python -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fail
.venv\Scripts\python.exe -c "import numpy" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
.venv\Scripts\python.exe demo.py
if errorlevel 1 goto fail
exit /b
:fail
echo Check Python 3.10+ and internet access for initial setup.
pause
