# 酒店评论情感分类 GPU 训练交接

## 交接状态

2026-12-11，目标是课程课题一争取高分，主指标为宏平均 F1。课程要求使用 Laya-Multilingual 322M、快照 `1720e3e`、`laya==0.4.12`，冻结编码器，只训练原生决策头；报告准确率、宏 F1、两类召回率、15 等宽分箱 ECE 和单条耗时。正式 PK 离线，教师审核数据、固定划分与评测接口尚未取得。

本仓库的公开数据已固定为训练 5435、验证 1165、测试 1165 条；`0=负向，1=正向`。先保持这些文件不变，让新实验可比。原始 CSV、固定划分、数据摘要均随仓库提供；`hotel.py prepare` 可重建划分，但日常训练不必运行它。数据来源：https://github.com/SophonPlus/ChineseNlpCorpus/tree/master/datasets/ChnSentiCorp_htl_all 。教师数据到位后需替换划分并从指定原始快照重新训练。

已完成的 CPU 结果如下，均为同一完整验证集：

| 模型 | 宏 F1 | 准确率 | 负类召回 | 正类召回 | 校准后 ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 字符 TF-IDF + 逻辑回归 | 86.594% | 88.927% | 75.137% | 95.244% | 0.01179 |
| Laya 决策头，全量 2 轮 | 80.819% | 84.034% | 68.579% | 91.114% | 0.02166 |

原全量模型第 1/2 轮验证宏 F1 分别为 76.956%/80.819%。编码器摘要未变，头参数有变化；抽查两条样本独立重载分数差为 0。`results/full/head.safetensors`（约 57 MiB）和 `metrics.json` 已保留，可在下载基础模型后直接推理。基础权重约 614 MiB，通过脚本恢复，不进 Git。虚拟环境、试跑权重及基线 joblib 不进 Git；基线可运行 `python hotel.py baseline` 重建。

CPU 对照在迁移时已停止：`results/accum8/train.log` 只到第一轮训练结束，随后正在评估；没有最终 metrics、没有完整对照结论。`lr3e5` 尚未开始。保留旧日志作为执行记录，不当成实验结果。

## 新 NVIDIA 机器安装

以下以 Linux/WSL、Python 3.13、支持 CUDA 的 NVIDIA 驱动为例。先运行 `nvidia-smi` 确认显卡和驱动。项目使用官方 PyTorch 2.9.1 CUDA 12.8 wheel；若驱动不支持，应更新驱动或按官方列表选择兼容的 12.6 wheel，保持 PyTorch 版本一致。

```bash
git clone https://github.com/Kuroneko-avi/homework-xyc.git
cd homework-xyc
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python download_model.py
```

Windows 原生环境可用 `py -3.13 -m venv .venv`，激活命令为 `.venv\Scripts\Activate.ps1`，其余 `python` 命令相同。下载脚本允许正常使用环境中的网络代理；训练入口会强制 Hub/Transformers 离线。不要安装 `requirements-cpu.lock` 覆盖 CUDA 版 torch；它只是旧 CPU 环境的完整记录。官方 wheel 列表：https://pytorch.org/get-started/previous-versions/ 。

下载脚本固定完整 revision `1720e3e3357cfe1e281542e223f8273b0890ca34`，并校验基础权重 SHA-256 `9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204`。第一次需要联网取得模型和依赖，之后训练、预测不需联网。

## 先验收，再跑对照

```bash
python decision.py train --run gpu_smoke --device cuda --epochs 1 --train-limit 4 --valid-limit 4 --grad-accum 8
python decision.py predict --run full --device cuda --input data/probes.csv --output results/full/gpu_probes.csv
python experiments.py --device cuda --prefix gpu_v1
```

第一条只验证 GPU 前向、反向、保存、冻结摘要和重载，不用于性能结论。运行名不能覆盖已有权重；重试用新名，例如 `gpu_smoke2`。本机只有 CPU，GPU 实机验收需在目标机器完成。

第三条是普通前台脚本，顺序执行以下三个全量训练，不创建任何 scheduled task：

| 名称后缀 | 微批量 | 累积步数 | 有效批量 | 头学习率 | 轮数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 2 | 1 | 2 | 1e-4 | 2 |
| accum8 | 2 | 8 | 16 | 1e-4 | 2 |
| lr3e5 | 2 | 1 | 2 | 3e-5 | 2 |

三组均从原始快照开始，种子 42、512 tokens、相同数据和问题文本、交叉熵、FP32、AdamW、余弦学习率衰减到 1e-6。增加 GPU control 是为了使三组运行在同一硬件与数值环境；不要仅把新 GPU 结果和旧 CPU 结果比较后断言改进有效。累积改变优化器更新次数，报告时注明比较固定数据遍历轮数。

默认不启用混合精度。先完成同精度对照，后续若测试 AMP，再作为独立加速实验。CUDA 不可用时显式报错，不静默回退 CPU。当前没有 GPU 吞吐或显存实测，不承诺运行时长。

每组文件位于 `results/gpu_v1_<名称>/`：`train.log` 为过程日志；`history.json` 每轮更新训练/验证宏 F1、训练评估 NLL 和验证 NLL；`config.json` 与 `runtime.json` 记录配置、硬件及数据摘要；`head.safetensors` 为验证宏 F1 最佳的头；`metrics.json` 为完成校准及重载校验后的最终结果。`valid_predictions.csv` 是最佳轮的未校准预测，可结合 id 分析错例；其中置信度未应用最终温度。

**一轮结束后还要前向评估全部 5435 条训练样本和 1165 条验证样本，因此日志会短暂停留在 mean loss。** 此时不要仅因没有 step 输出就判定卡死。

实验全部完成后生成 `results/gpu_v1_summary.json`。脚本重跑会跳过已有最终 metrics 的实验；遇到只有部分文件的目录则停止，避免覆盖。注意：程序只保存决策头，不保存 AdamW 动量、调度器和随机数状态，**没有精确断点续训功能**。中断的实验请换前缀从头跑；`full` 旧头可用于推理，不作为这三组的训练起点。

Linux 后台运行可选：

```bash
nohup .venv/bin/python -u experiments.py --device cuda --prefix gpu_v1 > results/gpu_v1_queue.log 2>&1 &
tail -f results/gpu_v1_control/train.log
```

只选择前台或后台其中一种，避免重复启动。查看正在运行的那组日志。不要同时开启多个全量进程挤占同一张卡。`monitor.py` 只针对旧机器的 systemd 服务，GPU 机器无需运行它。

## 下一步如何决策

先检查三组的训练宏 F1、验证宏 F1 和 NLL。训练与验证都低，继续查优化和表示适配；训练高、验证低，考虑正则化或审核数据。只用验证集选择配置，不使用测试集调参。完成对照前，不把学习率、梯度累积或类别失衡定为已证实的根因。

已有只读诊断：同一平衡验证子集 128 条，原始 Laya 宏 F1 69.53%，旧全量头 81.94%；平衡训练抽样 128 条为 77.99%，尚不支持典型过拟合。标签与选项顺序正确；验证集仅约 1% 超长，截断不足以解释整体差距。明显差评仍会误判，同时数据含酒店回复、网站页脚及疑似标签噪声。不要未经审核直接改教师标签。

稳定提升后再做至少三种子复核；否定/转折补充训练语料须人工审核。`data/probes.csv` 仅六组独立诊断句对，不作训练数据或显著性证据。原生头不换成其他分类器，编码器不解冻。

最终候选确定后，单独运行一次保留测试集评估，例如：

```bash
python decision.py evaluate --run gpu_v1_accum8 --device cuda --input data/test.csv --output results/gpu_v1_accum8/test.csv
```

这里只举运行名例子，实际选择验证集胜出的模型。计时含单条分词与计算，不含加载、文件写盘。校准 ECE 在当前验证集上属于拟合内结果，应以独立测试结果评价泛化；温度缩放不改变宏 F1。

## 文件导航

- `decision.py`：原生决策头训练、离线预测、评测、冻结与重载检查。
- `experiments.py`：三个 GPU 对照的串行入口。
- `hotel.py`：预演数据划分、TF-IDF 基线、指标和温度缩放。
- `diagnose.py` / `data/probes.csv`：否定与转折句对诊断。
- `results/full/`：已完成旧 CPU 全量结果及可用头权重；`results/accum8/`：已中止的 CPU 对照记录。

下一位接手者先完成 GPU 小样本验收，再执行三组对照并读 `gpu_v1_summary.json`。用户偏好普通脚本监测，不创建应用定时任务。
