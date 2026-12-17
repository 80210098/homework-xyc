@echo off
cd /d "%~dp0..\.."
if not exist ".venv\Scripts\activate.bat" (
  echo [错误] 未找到项目虚拟环境: %CD%\.venv
  echo 请先在项目根目录执行: py -3.13 -m venv .venv
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "TOKENIZERS_PARALLELISM=false"
call ".venv\Scripts\activate.bat"
echo ============================================================
echo  项目目录: %CD%
echo  Python  : 已激活 .venv 虚拟环境
echo  提示    : 推理前可设置 set HF_HUB_OFFLINE=1
echo            set TRANSFORMERS_OFFLINE=1
echo ============================================================
cmd /k
