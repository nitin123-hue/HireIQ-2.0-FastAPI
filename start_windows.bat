@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3 -m venv .venv || goto :failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
".venv\Scripts\python.exe" run_hireiq.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Setup or startup failed. Read the terminal error and README_FIRST.md.
pause
exit /b 1
