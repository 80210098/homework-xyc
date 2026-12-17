@echo off
cd /d "%~dp0"
setlocal
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
runtime\python.exe -E -s -B -X utf8 offline.py web %*
if errorlevel 1 exit /b 1
