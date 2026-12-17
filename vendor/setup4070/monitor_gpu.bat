@echo off
title NVIDIA GPU Monitor (refresh every 2s)
echo 每 2 秒刷新一次显卡状态，按 Ctrl+C 退出。
echo.
nvidia-smi -l 2
