@echo off
setlocal
set "ROOT=%~dp0..\.."
cd /d "%ROOT%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [错误] 未找到虚拟环境: "%PY%"
  pause
  exit /b 1
)
if not exist "%ROOT%\vendor\laya\model.safetensors" (
  echo [错误] 未找到基础模型 vendor\laya\model.safetensors
  echo 请先执行: "%PY%" download_model.py
  pause
  exit /b 1
)
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONUTF8=1"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "RUN=gpu_smoke4070_probe_%STAMP%"
echo ============================================================
echo  使用 gpu_weighted 决策头做离线推理（12 条否定/转折样例）
echo  独立输出目录: results\%RUN%
echo ============================================================
"%PY%" decision.py predict --run gpu_weighted --device cuda --input data\probes.csv --output "results\%RUN%\probes.csv"
if errorlevel 1 (
  echo [错误] 推理失败，请查看上面的报错。
  pause
  exit /b 1
)
"%PY%" diagnose.py %RUN%
if errorlevel 1 (
  echo [错误] 诊断失败。
  pause
  exit /b 1
)
echo.
echo --- probes.csv ---
type "results\%RUN%\probes.csv"
echo.
echo --- probes.json ---
type "results\%RUN%\probes.json"
echo.
pause
