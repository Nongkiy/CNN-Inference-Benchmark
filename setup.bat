@echo off
setlocal
cd /d "%~dp0"
py -3.13 -c "import sys" >nul 2>&1
if not errorlevel 1 (
    py -3.13 -B "%~dp0portable.py" setup
) else (
    python -B "%~dp0portable.py" setup
)
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Setup stopped with exit code %RESULT%.
exit /b %RESULT%
