# 酒店评论情感分类 GPU 训练交接

## 2026-12-12 开头复读版

本轮按完整验证集宏 F1 选出 [gpu_opening](results/gpu_opening/)。它使用上一轮的原生决策头及同一冻结编码器。对清理后至少 65 字、且能在断句标点处截取开头的评论，分别计算全文和开头段的正向减负向 logit 差，再按 60% 全文、40% 开头求和。其余评论只计算全文。两次评分均对两种选项顺序取平均。验证集中 652/1165 条触发复读，温度参数为 1.156929。训练集、验证集和测试集文件的 SHA-256 与上轮一致。

| 指标 | 上一版全文 | 开头复读版 |
| --- | ---: | ---: |
| 验证宏 F1 | 88.299% | **88.887%** |
| 公开测试宏 F1 | 88.479% | **88.506%** |
| 测试准确率 | 89.871% | 89.957% |
| 测试负类召回 | 87.466% | 86.376% |
| 测试正类召回 | 90.977% | 91.604% |
| 测试 ECE（15 箱） | 0.04381 | 0.03727 |
| 单条预热后平均耗时，RTX 4060 Laptop | 35.00 ms | 67.78 ms |

公开测试的 1165 条评论中，新版纠正了 11 条，新增 10 条误判。正评判对数从 726 增至 731，负评判对数从 321 降至 317。宏 F1 差值为 +0.027 个百分点；10,000 次按真实类别分层的配对 bootstrap 给出的 95% 区间为 −0.832 至 +0.881 个百分点。该区间未计入重复使用公开测试集的选择效应。本轮先复测了总体评价分句候选，再复测按验证集选定的开头候选。独立教师数据尚未提供。

对上轮末阶段种子 42、43、44 的三个头施加相同规则，各自在验证集上从 87.795%、88.013%、88.299% 升到 88.635%、88.635%、88.887%。现有 6 组行为诊断中保持 5 组全对，仍误判“位置虽然方便，但我不会推荐这家酒店”。[种子复核](results/gpu_opening/seed_check.json) · [验证选型](results/gpu_opening/round2_selection.json) · [完整对照](results/gpu_opening/comparison.json) · [测试逐条预测](results/gpu_opening/test.csv)

在项目 GPU 环境执行以下命令，可从原头重建配置并用自带探针离线预测。恢复其他机器的推理只需要指定的基础快照，以及同一运行目录内的 `head.safetensors` 和 `metrics.json`。

```shell
python calibrate_excerpt.py --source gpu_weighted --run repro_opening --kind opening --weight 0.4 --device cuda
python decision.py predict --run repro_opening --device cuda --input data/probes.csv --output results/repro_opening/probes.csv
```

## 2026-12-12 总体评价分句复读实验

本轮沿用原来的训练、验证和测试划分，比较对象是上一轮的 `gpu_weighted`。在 1165 条验证评论中，有 403 条可以从多分句评论里抽取包含总体评价、再住意愿、推荐、满意度或失望表达的原文。使用同一原生头，先对全文的正反选项顺序打分，再对最多三个表态分句打分，按 80% 全文、20% 分句合并正向减负向的 logit 差。没有独立分句时沿用全文分数。温度在验证集上重新拟合。

| 末阶段种子 | 上一轮全文宏 F1 | 加入分句宏 F1 |
| --- | ---: | ---: |
| 42 | 87.795% | 87.904% |
| 43 | 88.013% | 88.195% |
| 44 | 88.299% | 88.572% |

种子 44 的验证集正评判对数由 737 增至 740，负评判对数均为 310。该候选的头权重与上一轮逐字节相同。开发中也比较了两种顺序的联合损失、训练集交叉预测软标签、逐字切分、浅层表示、训练集例句和调整评论在输入中的位置。它们的成绩按同一完整验证集统计。

这一组在公开测试复测的宏 F1 为 88.194%，上轮为 88.479%；有三条原本正确的评论被改错。单条耗时为 63.930 ms。复现命令为 `python calibrate_excerpt.py --source gpu_weighted --run repro_verdict --device cuda --kind verdict --weight 0.2`。预测入口按运行目录内的 `metrics.json` 加载取段方式、权重和温度。

## 2026-12-12 本机 GPU 复核

本轮使用 Python 3.13、PyTorch 2.9.1+cu128、RTX 4060 Laptop GPU（8 GiB）和指定的 Laya 快照。复算字符 TF-IDF 基线，固定验证集宏 F1 为 86.594%。`data/train.csv`、`valid.csv`、`test.csv` 沿用原划分，分别为 5435、1165、1165 条。教师审核数据和评测接口仍待提供。

| 实验 | 验证集宏 F1 |
| --- | ---: |
| 交接的 CPU 全量头 | 80.819% |
| GPU 两轮原配置，微批量 2 | 81.738% |
| GPU 两轮，累积 8 步 | 75.251% |
| GPU 两轮，头学习率 3e-5 | 72.315% |
| 住客评价提示、类别加权、EMA，种子 42 / 43 / 44 | 87.317% / 86.353% / 86.860% |

`python experiments.py --device cuda --prefix <新名称> --cached` 可复现三组 GPU 对照。缓存存放在 `vendor/features/`，内容是指定冻结编码器的 FP32 输出；训练和部署使用同一原生决策头。最佳权重通过部署路径独立重载，再对完整验证集校准温度。缓存仅供训练使用。

第一阶段用 `python cached_train.py --run <新名称> --device cuda --epochs 12 --grad-accum 2 --head-lr 0.0001 --prompt guest --balance-loss --ema-decay 0.995 --seed 42 --train-metrics`。每条输入最多 512 tokens，微批量 2。提示描述两种总体评价，对带日期的宾馆回复及站点页脚做确定性清理，保留住客补充点评。训练损失按训练标签频数的负二分之一次幂加权，验证选择 EMA 权重。种子 42 第 8 轮在三组中最高，保留测试宏 F1 为 88.045%，同期基线为 88.360%。

第二阶段从这份头重新启动 AdamW，使用正反两种选项顺序。同一决策头对两个顺序分别评分，把差值还原为正向减负向后平均，验证集拟合一个温度；两种输入可以合成微批量 2。种子 42 最佳轮为第 3 轮，验证宏 F1 为 88.122%，公开测试复测为 88.152%。测试集已用于多轮开发后的复测，后续成绩应与真正独立的教师 PK 区分。

### 最终候选及复现

最终候选为 [gpu_weighted](results/gpu_weighted/)。对训练集做五折分层交叉预测，每折的 TF-IDF 词表、IDF 和逻辑回归只拟合其余四折。令 `p` 为模型给该条训练评论原标签的概率，按 `0.25 + p²` 对原标签的交叉熵加权，在各类内归一为均值 1，再乘类别权重。这样能减小部分训练样本的影响。推理只加载冻结的 Laya 编码器、一个原生决策头和验证温度。末阶段训练 8 轮，种子 44，第 2 轮验证宏 F1 最高。

从指定基础快照、现有固定数据和空的运行目录开始复现。以下命令都在项目根目录、已激活的 GPU 环境内执行。

```shell
python cached_train.py --run repro_guest --device cuda --prompt guest --epochs 12 --grad-accum 2 --head-lr 0.0001 --balance-loss --ema-decay 0.995 --seed 42 --train-metrics
python cached_train.py --run repro_order --device cuda --init-run repro_guest --prompt guest --second-prompt guest_flip --epochs 8 --grad-accum 2 --head-lr 0.000045 --label-smoothing 0.04 --balance-loss --ema-decay 0.995 --seed 42
python hotel.py training-agreement
python cached_train.py --run repro_weighted --device cuda --init-run repro_order --prompt guest --second-prompt guest_flip --epochs 8 --grad-accum 4 --head-lr 0.000035 --label-smoothing 0.04 --balance-loss --ema-decay 0.99 --seed 44 --agreement-weights vendor/train_agreement.json
```

| 公开测试集，1165 条 | TF-IDF 基线 | 最终 Laya |
| --- | ---: | ---: |
| 宏平均 F1 | 88.360% | **88.479%** |
| 准确率 | **90.215%** | 89.871% |
| 负类召回 | 79.837% | **87.466%** |
| 正类召回 | **94.987%** | 90.977% |
| ECE，15 等宽置信度箱 | **0.02120** | 0.04381 |
| 本机单条平均耗时，预热后 | **0.623 ms**（CPU） | 35.005 ms（GPU） |

验证集宏 F1 从 86.594% 升至 88.299%。测试集中，负评判对数从 293 升至 321（共 367 条），正评判对数从 758 降至 726（共 798 条）。温度缩放使验证 ECE 从 0.04282 降至 0.02604，但测试 ECE 从 0.03701 升至 0.04381。10,000 次按真实类别分层的配对 bootstrap 给出的测试宏 F1 差值 95% 区间为 −1.980 至 +2.206 个百分点，点估计为 +0.119 个百分点。区间未计入开发过程中多次测试的选择效应。

第一阶段独立重训三次，第二阶段在同一第一阶段头上分别用种子 42/43/44 续训，验证宏 F1 分别为 88.122%、88.157%、88.139%。末阶段选定种子 44 的第 2 轮后，固定同一起始头、8 轮余弦日程和第 2 轮检查点，用种子 42、43 复核。三个末阶段种子（42/43/44）在完整验证集上的宏 F1 为 87.795%、88.013%、88.299%，均超过同集基线。复核命令沿用第三阶段训练命令，设置新运行名、对应的 `--seed` 和 `--stop-after 2`。

候选按验证宏 F1 比较，三次公开测试的候选依次为 `gpu_guest_s42`、`gpu_order` 和 `gpu_weighted`；测试标签未进入训练、温度拟合或阈值选择。重复运行最终部署入口，去掉全部验证真值，仅提供 id 和评论，1165 条预测的类别与置信度逐条复现。

在原有 6 组否定/转折探针上，最终头有 5 组两句均正确，基线为 2 组。“不会推荐这家酒店”判负正确；加上“位置虽然方便，但”后误判为正，置信度 0.843。“我会再住/我不会再住”以及“整体挺满意/整体也不满意”两组均判对。探针只用于诊断。

部署需要同一目录下的 [head.safetensors](results/gpu_weighted/head.safetensors) 和 [metrics.json](results/gpu_weighted/metrics.json)。权重 SHA-256 为 `02bbd4466e7ad5cf8616ae1b38e5107b83778806f2494d477ddfcdb7d85b0d13`。编码器摘要与原交接一致，完整验证集缓存分数与重载分数最大绝对差为 0.000018。逐条预测、混淆矩阵、配对区间及候选选择见 [test.csv](results/gpu_weighted/test.csv)、[test.metrics.json](results/gpu_weighted/test.metrics.json)、[comparison.json](results/gpu_weighted/comparison.json) 和 [selection.json](results/gpu_weighted/selection.json)。

## 2026-12-11 原 CPU 机器交接记录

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
