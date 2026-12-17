@echo off
setlocal
set "ROOT=%~dp0..\.."
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [错误] 未找到虚拟环境: "%PY%"
  echo 请先在项目根目录执行: py -3.13 -m venv .venv
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
echo === 项目环境检查 ===
"%PY%" "%~dp0gpu_check.py"
if errorlevel 1 (
  echo.
  echo [错误] 环境检查未通过，请查看上面的输出。
) else (
  echo.
  echo [完成] 环境检查通过。
)
pause
