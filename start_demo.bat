@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
".venv\Scripts\python.exe" -u demo.py %*
if errorlevel 1 pause
