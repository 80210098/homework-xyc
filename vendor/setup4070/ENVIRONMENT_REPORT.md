# RTX 4070 环境部署验收报告

生成时间：2026-12-13（本机时间）
项目路径：`D:\GitHub\homework-xyc`
执行方式：全部步骤在本机实际执行，报告中的数值均来自真实命令输出（日志见 `setup_log.txt`）。

## 1. 结论摘要

- 环境部署完成，GPU 前向与反向传播在本机实测通过，未出现 CPU 静默回退。
- 指定快照基础模型已下载并核对 SHA-256，与课程要求一致；决策头哈希与旧机一致。
- 离线推理 12 条样例的预测类别与旧机逐条相同，置信度最大绝对差 `6.48e-07`。
- 小样本训练与编码器特征缓存训练两条路径均跑通，编码器摘要未变、决策头有更新、重载一致性检查通过。
- 当前已具备正式 GPU 训练条件；但本轮未启动任何全量训练（按要求）。

## 2. 硬件与操作系统

| 项目 | 实测值 |
|---|---|
| 操作系统 | Microsoft Windows 11 家庭中文版，10.0.26100（24H2），64 位 |
| 系统架构 | x64（AMD64） |
| CPU | Intel Core i7-14700HX，20 核 / 28 逻辑处理器 |
| 内存 | 31.71 GB |
| 显卡 | NVIDIA GeForce RTX 4070 Laptop GPU（WDDM 模式） |
| 显存 | 8,585,216,000 字节 = **7.99 GiB**（`nvidia-smi` 显示 8188 MiB） |
| 计算能力 | sm_89，Compute Capability (8, 9) |
| NVIDIA 驱动 | 566.24（WMI 显示 32.0.15.6624） |
| 驱动支持 CUDA | 12.7（`nvidia-smi` 右上角） |
| 磁盘剩余 | C: 39.3 GB，D: 64.6 GB（部署完成后） |

说明：驱动版本 566.24 原生支持到 CUDA 12.7，课程指定的 `torch 2.9.1+cu128` 依赖 CUDA 12.x 小版本兼容机制运行，本机实测前向与反向均正常，因此**未重装驱动**。`Win32_VideoController.AdapterRAM` 报 4 GB 是 WMI 的 32 位截断缺陷，真实显存以 `nvidia-smi` 与 `torch.cuda.get_device_properties` 为准。

## 3. 软件与依赖

| 项目 | 版本 / 路径 |
|---|---|
| Python | 3.13.17（`%LOCALAPPDATA%\Programs\Python\Python313`，用户级安装，`py -3.13` 可用） |
| 项目虚拟环境 | `D:\GitHub\homework-xyc\.venv`（Python 3.13.17） |
| Git | 2.56.1.windows.2（`C:\Program Files\Git`） |
| GitHub Desktop | 已安装（winget `GitHub.GitHubDesktop`） |
| winget | v1.6.10121 |
| PyTorch | 2.9.1+cu128 |
| CUDA Runtime | 12.8（torch 内置） |
| Laya | 0.4.12 |
| Transformers | 4.57.3 |
| huggingface_hub | 0.36.2 |
| tokenizers | 0.22.2 |
| safetensors | 0.8.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| joblib | 1.6.0 |
| pip | 26.3.1 |

`pip check` 输出 `No broken requirements found.`；完整锁定清单见 `requirements-4070.lock`（由 `.venv` 的 `pip freeze` 生成，其中 torch 一行记录了本地 wheel 的绝对路径与哈希）。

机器上原有的 Anaconda 3（Python 3.9.13）与 Python 3.12.15 未卸载、未改动，项目只使用自建 `.venv`。

## 4. 项目与 Git 状态

| 项目 | 实测值 |
|---|---|
| 仓库地址（origin） | `https://github.com/80210098/homework-xyc.git` |
| 本地路径 | `D:\GitHub\homework-xyc` |
| 当前分支 | `main`，跟踪 `origin/main` |
| HEAD | `1fe32656235a4b25c4c8d028f9f384d9879a3fe8` |
| `origin/main` | `1fe32656235a4b25c4c8d028f9f384d9879a3fe8`（与 HEAD 一致，仓库无更新） |
| upstream | 未添加（本次未需要，且未做任何 push） |
| 工作区 | 干净，无受版本控制文件的改动 |

克隆使用 Git Credential Manager 的浏览器 OAuth 流程完成认证（凭证已存入 Windows 凭据管理器的 `git:https://github.com` 条目），未在任何位置记录密码或 Token。

GitHub Desktop 已安装但**从未启动过**（`%APPDATA%\GitHub Desktop` 不存在），本次克隆走命令行 + GCM，未使用它。它可以在启动并登录后通过 “File → Add local repository” 直接添加 `D:\GitHub\homework-xyc`（该目录是标准 Git 工作区），无需重新克隆。

## 5. 数据与模型完整性

| 文件 | 实测 SHA-256 / 说明 | 与预期 |
|---|---|---|
| `data/train.csv` | `b235f506…96edca19`，5435 条 | 一致 |
| `data/valid.csv` | `71aaf0cc…e2052dbd8`，1165 条 | 一致 |
| `data/test.csv` | `cd9cfdd3…5991990fb7`，1165 条 | 未提供预期值，未改动 |
| `data/probes.csv` | 12 条，6 组句对 | 一致 |
| `vendor/laya/model.safetensors` | `9d628fd9…5aa8f204`，614 MB | 一致 |
| `results/gpu_weighted/head.safetensors` | `02bbd446…5b0d13`，59,880,768 字节 | 一致 |

数据条数用 Python `csv` 模块统计（非文件行数），与 `data/manifest.json` 记录的 5435 / 1165 / 1165 完全一致。未运行 `hotel.py prepare`，未修改任何数据文件。

模型目录结构齐全：`config.json`、`encoder/config.json`、`rl_agent_config.json`、`tokenizer/`（`tokenizer.json` 33.6 MB、`tokenizer_config.json`）、`model.safetensors`。

## 6. GPU 验证（实际运行）

```
Python: 3.13.17
PyTorch: 2.9.1+cu128
CUDA Runtime: 12.8
CUDA Available: True
GPU: NVIDIA GeForce RTX 4070 Laptop GPU
VRAM GB: 8.0   (8,585,216,000 字节)
Compute Capability: (8, 9)
GPU forward and backward test passed.
Peak allocated MB: 36.1
```

测试内容为 1024×1024 矩阵乘、平方、求均值并 `backward()`，随后断言梯度存在且全部有限、张量确实位于 `cuda` 设备。CUDA 不可用时脚本直接断言失败，不存在静默回退 CPU 的路径（`decision.py` 亦在 `--device cuda` 且 CUDA 不可用时直接报错退出）。

## 7. 离线推理验收

环境变量：`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`TOKENIZERS_PARALLELISM=false`、`PYTHONUTF8=1`，并清空 HTTP 代理。

命令：

```
decision.py predict --run gpu_weighted --device cuda --input data/probes.csv --output results/gpu_smoke4070_probe_20261213_161659/probes.csv
diagnose.py gpu_smoke4070_probe_20261213_161659
```

结果（与 `results/gpu_weighted/probes.csv` 逐条比较）：

| 检查项 | 结果 |
|---|---|
| 样本 ID 一致 | 是（1–12 全同） |
| 预测类别 | `1,0,1,0,0,1,1,1,1,1,1,0`，与历史记录**完全一致**，0 条不一致 |
| 置信度最大绝对差 | `6.478e-07` |
| NaN / Inf | 无 |
| 置信度范围 | 最小 0.5335，最大 0.9617，全部落在 (0,1) |
| 6 组否定/转折句对 | 5 组两句全对（a、b、d、e、f），c 组仍误判 |
| 端到端耗时（12 条，含模型加载） | 22.6 s |

c 组（“位置虽然方便，但我不会推荐这家酒店”）判为正向、置信度 0.8431，与旧机记录的已知误判一致，说明迁移未引入新的行为差异。原有的 `results/gpu_weighted/` 未被覆盖。

## 8. 小样本训练验收

```
decision.py train --run gpu_smoke4070_train_20261213_161659 --device cuda --epochs 1 --train-limit 16 --valid-limit 16 --grad-accum 4
```

| 检查项 | 实测值 |
|---|---|
| 实际设备 | `cuda`（`runtime.json.device`），GPU 名称正确 |
| 训练损失 | `0.6805403`（有限值） |
| 验证宏 F1（仅 16 条，不作性能结论） | 0.6761 |
| 编码器冻结 | `encoder_sha256 = eb8d1ed738acc3b7104d0ac54db838e392395634a4afdfb1016d1c863f5d64ed`，与已知摘要一致，前后未变 |
| 决策头更新 | `head_changed = true` |
| 重载一致性 | `reload_max_abs_delta = 0.0` |
| 产物 | `head.safetensors`（58.5 MB）、`metrics.json`、`history.json`、`config.json`、`runtime.json`、`valid_predictions.csv` 全部生成 |
| 耗时 | 24.4 s |
| CUDA OOM / 运行时错误 | 无 |

## 9. 编码器特征缓存训练验收

`cached_train.py --help` 确认支持 `--train-limit`、`--valid-limit`、`--prompt guest`、`--grad-accum`，因此按小样本方式执行：

```
cached_train.py --run gpu_smoke4070_cache_20261213_161659 --device cuda --epochs 1 --train-limit 16 --valid-limit 16 --grad-accum 4 --prompt guest
```

| 检查项 | 实测值 |
|---|---|
| 使用已有冻结编码器 | 是，`configure_features(last)` + `encoder.requires_grad_(False)` |
| 只训练原生决策头 | 是（`CachedEncoder` 替换编码器，仅优化头参数） |
| 特征缓存生成与读取 | 生成 `vendor/features/c5810e8f…b983089.npy`（16.76 MB），随后从缓存读取训练 |
| 缓存与重载分数最大绝对差 | `7.63e-06`（断言阈值 rtol 1e-3 / atol 5e-3 通过） |
| 编码器摘要 | `eb8d1ed7…f5d64ed`，未变 |
| 决策头更新 | `head_changed = true` |
| 训练/验证宏 F1（16 条） | 0.8057（重载后复算一致） |
| 损失 | `0.4060209`（有限值） |
| 耗时 | 24.4 s |
| 产物 | `head.safetensors`、`metrics.json`、`history.json`、`config.json`、`runtime.json`、`valid_predictions.csv` |

缓存文件名由编码器摘要 + torch 版本 + 设备名 + matmul 精度 + 输入 token 序列共同决定，因此本机缓存与旧机 4060 的缓存互不混用，首次在本机运行时自动重建。

## 10. 显存与耗时实测

| 场景 | 实测 |
|---|---|
| 桌面空闲（整卡占用） | 约 1,100 MiB |
| 小样本训练期间整卡峰值 | 3,826 MiB（含桌面约 1.1 GiB，进程侧约 2.7 GiB） |
| `gpu_check.py` 前向/反向峰值（torch 统计） | 36.1 MB |
| 12 条离线推理端到端（含加载） | 22.6 s |
| 16 条训练 + 16 条验证（1 轮） | 24.4 s |
| 16 条缓存训练（1 轮，含首次编码 32 条） | 24.4 s |

以上都是小样本验收数据，不能外推到全量训练时长；全量 5435 条 × 多轮的显存与耗时需在正式训练时实测。

## 11. 辅助脚本（`vendor/setup4070/`）

| 文件 | 作用 | 测试情况 |
|---|---|---|
| `check_gpu.bat` | 双击检查 Python/PyTorch/CUDA/Laya 版本、显卡、显存、CUDA 可用性、计算能力 | 已实际运行，输出正确 |
| `open_terminal.bat` | 进入项目根目录、激活 `.venv`、UTF-8，保留可继续输入的终端 | 逻辑经静态核对；因以 `cmd /k` 常驻，未做自动化运行验证 |
| `monitor_gpu.bat` | `nvidia-smi -l 2` 每 2 秒刷新 | `nvidia-smi` 已实测可用；该脚本常驻，未做自动化运行验证 |
| `test_inference.bat` | 用 `gpu_weighted` 决策头跑 12 条样例并诊断，每次生成新的时间戳目录 | 已实际运行，生成 `results/gpu_smoke4070_probe_20261213_163012/`，未覆盖原实验 |
| `gpu_check.py` | 完整 GPU 验收程序（含前向/反向断言） | 已实际运行通过 |
| `requirements-4070.lock` | `.venv` 的 `pip freeze` 结果（32 行） | 已生成 |
| `setup_log.txt` | 本次部署的命令输出汇总 | 已生成 |

所有脚本用 `%~dp0` 相对定位，未写死用户名；批处理以 **GBK + CRLF** 保存以匹配中文 Windows 控制台（最初写成 UTF-8 + LF 时 cmd 解析失败，已修正并重测）。

## 12. 遇到的问题及处理

1. **winget 的 msstore 源证书异常**：直接 `winget install` 报 `0x8a15005e` 证书不匹配。改为显式 `--source winget` 后正常安装。
2. **本机无 Python / Git / GitHub Desktop**：全部经 winget 安装；Python 为用户级安装，未影响原有 Anaconda 与 Python 3.12。
3. **私有仓库认证**：`git clone` 首次因缺少凭证失败（仅留下空 `.git` 骨架，已清理后重克隆）。改用 Git Credential Manager 的浏览器 OAuth 流程，由本人在浏览器完成授权，随后克隆成功。
4. **网络代理异常**：Clash（`127.0.0.1:7890`）原处于「全局模式 + GLOBAL=DIRECT」，境外 HTTPS 全部被重置。经排查后将其临时切到规则模式，本人随后修复节点，之后 GitHub / HuggingFace / PyTorch 均恢复 200。当前代理模式为全局（由本人设置），节点可用。
5. **PyTorch 官方源下载停滞**：`download.pytorch.org` 直连返回 403，走 pip 时下载到 796 MB / 2862 MB 后停滞。改用上海交大镜像（`mirrors.sjtug.sjtu.edu.cn/pytorch-wheels/cu128`）下载同一 wheel，文件大小 2,862,036,321 字节与官方 Content-Length 一致后本地安装，版本仍为 `2.9.1+cu128`。
6. **HuggingFace 访问**：使用官方镜像端点 `HF_ENDPOINT=https://hf-mirror.com` 获取同一仓库同一 revision 的文件，`download_model.py` 内置的 SHA-256 校验通过（`9d628fd9…5aa8f204`），未替换成其他版本。
7. **批处理编码**：首版 `.bat` 为 UTF-8 + LF，cmd 报 `'hon.exe"' 不是内部或外部命令`。改为 GBK + CRLF 后正常。

## 13. 尚未解决 / 未验证

1. **未做物理断网测试**。离线推理是在设置 `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` 且清空 HTTP 代理的条件下成功的，但当时网卡仍处于连通状态。这与“拔掉网线/关闭 Wi-Fi 后仍能推理”不是同一件事，后者本轮未验证（会中断远程操作）。
2. **未做全量训练**，也未跑 `experiments.py` 的三组对照、未用测试集评测——按要求本轮只做环境验收。
3. `open_terminal.bat` 与 `monitor_gpu.bat` 属于常驻交互脚本，未做自动化执行验证，仅核对了内容与路径逻辑。
4. 驱动 566.24 只原生支持 CUDA 12.7。当前 `cu128` 实测可用；若后续出现与驱动相关的 CUDA 报错，再考虑升级到支持 12.8 的驱动（本轮未改动驱动，也未重启）。
5. `results/gpu_verdict/head.safetensors` 等旧实验目录仅做了存在性与大小核对，未逐一重跑其指标。

## 14. 常用命令速查

```bat
:: 环境检查
vendor\setup4070\check_gpu.bat

:: 打开已激活 .venv 的终端
vendor\setup4070\open_terminal.bat

:: 12 条否定/转折样例离线推理 + 诊断
vendor\setup4070\test_inference.bat

:: 手动推理（终端内）
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
.venv\Scripts\python decision.py predict --run gpu_weighted --device cuda --input data/probes.csv --output results\my_run\probes.csv
```

正式训练（下一阶段，本次未执行）：

```bat
.venv\Scripts\python cached_train.py --run <新名称> --device cuda --prompt guest --epochs 12 --grad-accum 2 --head-lr 0.0001 --balance-loss --ema-decay 0.995 --seed 42 --train-metrics
```
