@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
".\runtime\python.exe" -E -s -B -X utf8 -u toolbox.py predict %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo ERROR - See 00_*.txt and log.
pause
exit /b %rc%
