@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Project virtual environment missing. Run setup.bat.
    exit /b 2
)
"%~dp0.venv\Scripts\python.exe" -B "%~dp0portable.py" demo
exit /b %ERRORLEVEL%
