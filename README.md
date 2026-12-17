# 酒店评论情感判断：离线 PK 预演

[Windows RTX 4070 实验与 PK 推理归档](WINDOWS_4070.md) 收录两轮五折实验、E02_p0.03 温度校准权重和提交格式推理入口。该配置在公开开发集上的五折平均 Macro-F1 为 90.161%。

**[gpu_cv_marker_refit](results/gpu_cv_marker_refit/) 在 1,165 条公开测试评论上的宏 F1 为 91.477%，准确率为 92.532%。** 使用相同 6,600 条开发评论重训的 TF-IDF 加逻辑回归基线为 88.601%，宏 F1 相差 2.875 个百分点。开发集分层五折平均宏 F1 分别为 90.081% 和 87.684%。公开测试集在项目历史中已有多次复测，正式 PK 仍需教师独立数据。[测试对照](results/gpu_cv_marker_refit/test_comparison.json) · [五折结果](results/cv5/marker/summary.json) · [复现与迁移](HANDOFF.md)

完整模型的参考库由 Git LFS 管理。克隆后在仓库根目录运行 `git lfs pull`，按 [交接文档](HANDOFF.md) 安装依赖并用 `python download_model.py` 恢复指定基础快照。运行 `python verify_reference.py --run gpu_cv_marker_refit --device cuda` 可核验文件摘要与诊断预测。输入 CSV 只需 `review`，可带 `id`。此方案使用冻结 Laya 表示和字符特征构建训练参考库，正式 PK 前需确认教师对该输入方式的要求。

**历史固定划分**下，[gpu_depth90](results/gpu_depth90/) 的验证宏 F1 为 90.185%，公开测试复测为 88.755%。上一版 `gpu_opening` 分别为 88.887%、88.506%。字符 TF-IDF 测试基线为 88.360%。公开测试集经过多轮开发复测，正式 PK 待教师独立数据验证。

本机离线预测可运行 `.venv\Scripts\python decision.py predict --run gpu_depth90 --device cuda --input data/probes.csv --output results/gpu_depth90/probes.csv`。输入 CSV 需要 `review`，可带 `id`，输出为 `id,label,confidence`。迁移机器后先恢复指定基础快照，并携带运行目录中的 `head.safetensors`、`pooling.safetensors` 和 `metrics.json`。使用 `--run gpu_opening` 或 `--run gpu_weighted` 可运行之前的两个版本。

**换到 NVIDIA GPU 机器请先读 [HANDOFF.md](HANDOFF.md)**：包含 CUDA 安装、权重恢复、一键对照实验、旧成绩和续训限制。仓库附已完成的 CPU 全量决策头；基础模型由 `python download_model.py` 下载。下文保留 CPU 预演复现方式。

标签 `0=负向，1=正向`。本地使用公开预演数据。教师发包后需替换数据适配层，核对编号与输出格式，从原始快照重新训练。在固定划分实验中，验证集用于挑选检查点和拟合温度。五折实验在各自的训练部分建立参考库并划分内部校准集。两种流程均不根据测试分数改参数。

## 运行

在本目录执行，使用项目的 Python 3.13 虚拟环境；CPU 路径不依赖 CUDA。

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python hotel.py prepare
python hotel.py baseline
python diagnose.py
python decision.py train --run laya_pilot --epochs 1 --train-limit 128 --valid-limit 128
python decision.py predict --run laya_pilot --input data/probes.csv --output results/laya_pilot/probes.csv
python diagnose.py laya_pilot
```

全量训练使用 `python decision.py train --run full --epochs 2`。默认用全部训练集和全部验证集；限量模式仅用于流程验证，每类取相同数量。若教师设备支持 CUDA，可显式指定 `--device cuda`。正式候选确定后，以 `python decision.py evaluate --run full --input data/test.csv --output results/full/test.csv` 在预演保留集评估；该入口按单条计时，含分词和模型计算、不含加载和文件写盘。另一个 `predict` 入口只要求 `review` 列（可选 `id`），输出临时格式 `id,label,confidence`，不需要真值。

## 数据、模型和验收

- 数据为下载目录中已有的 `ChnSentiCorp_htl_all.csv`。`data/manifest.json` 记录来源文件 SHA-256 与样本数；归一化键用于去重、不改写模型输入。剔除空文本和冲突标签组后按类分层固定划分。`data/probes.csv` 是独立构造的六组行为测试，不是教师数据、人工审核的训练语料或统计显著性证据。
- 依赖使用 `laya==0.4.12`；基础权重 `convaiinnovations/laya-multilingual` 的完整 revision 为 `1720e3e3357cfe1e281542e223f8273b0890ca34`，位于 `vendor/laya/`。`model.safetensors` SHA-256 为 `9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204`。搬迁时同时保留基础快照、训练后的 `head.safetensors`、温度所在的 `metrics.json` 及代码。代码在加载前强制 Transformers 和 Hub 离线。
- 选项顺序固定为“负向、正向”，最大长度 512，训练批大小 2；冻结编码器，只对原生决策头做 soft cross-entropy。每轮按验证集宏 F1 留存最佳头，训练结束比较整个编码器摘要、验证决策头发生变化，并从基础模型和保存的头独立重载复算。
- 校准仅改变置信度，不改变预测类别。混淆矩阵行是真实类别，列是预测类别，均按 `[负, 正]` 排列。`probes.json` 要求一对中的两句都判对才记为成功；反事实增强训练暂不启用，补充语料须先人工审核。
