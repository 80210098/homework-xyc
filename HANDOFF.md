# 酒店评论情感分类 GPU 训练交接

## 2026-12-13 全量模型公开测试复测

固定模型和温度后，对 1,165 条测试评论逐条预测，并按 id 复算全部结果。相同训练量的基线沿用 `hotel.baseline_model()`，与全量模型一样，用种子 42 对 6,600 条开发评论做分层划分，5,280 条拟合、1,320 条校准，最后在 6,600 条上重训。测试集未参与本次训练或校准，此前版本已多次在这份公开数据上复测。

| 模型 | 训练数 | 测试宏 F1 | 准确率 | 负类召回 | 正类召回 | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [TF-IDF + LR 全量重训](results/gpu_cv_marker_refit/tfidf_refit_test.metrics.json) | 6,600 | 88.601% | 90.386% | 80.654% | 94.862% | 0.00720 |
| [gpu_depth90](results/gpu_depth90/test.metrics.json) | 5,435 | 88.755% | 89.871% | 92.643% | 88.596% | 0.01901 |
| [gpu_cv_marker_refit](results/gpu_cv_marker_refit/test.metrics.json) | 6,600 | **91.477%** | **92.532%** | 91.008% | 93.233% | 0.02162 |

全量模型较等量训练的传统基线多判对 38 条负评、少判对 13 条正评，宏 F1 提高 2.875 个百分点。与上一版相比净多判对 31 条，但训练量也有增加。单条平均 119.59 ms，含分词与推理。[逐条预测](results/gpu_cv_marker_refit/test.csv) · [配对比较](results/gpu_cv_marker_refit/test_comparison.json)

## 2026-12-13 五折评估、全量重训与离线复核

固定分层五折的平均宏 F1 已达 **90.081%**，样本标准差 0.734 个百分点。相同折号的字符 TF-IDF 加逻辑回归为 87.684%，平均提升 2.397 个百分点。每条评论均有且仅有一次折外预测，已按 id、折号和类别逐条复核。相对基线改对 314 条、改错 206 条。合并折外预测的负类召回率由 77.746% 升至 87.717%，正类召回率由 95.248% 降至 93.059%，ECE 由 0.00978 降至 0.00888。

| 宏 F1 | 第 1 折 | 第 2 折 | 第 3 折 | 第 4 折 | 第 5 折 | 均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + LR | 87.538% | 89.733% | 86.944% | 87.262% | 86.942% | 87.684% |
| Laya marker 去掉字符特征 | 89.605% | 89.996% | 88.645% | 89.403% | 89.143% | 89.358% |
| Laya marker | 90.022% | 91.084% | 89.107% | 90.409% | 89.781% | 90.081% |

[协议](results/cv5/protocol.json) · [固定折号](results/cv5/folds.csv) · [基线](results/cv5/tfidf/summary.json) · [模型分折结果](results/cv5/marker/summary.json) · [逐条预测](results/cv5/marker/oof.csv) · [配对比较和否定转折关键词分组](results/cv5/marker/comparison.json)

开发池为原训练集与验证集合计 6,600 条，分层随机种子 42。每折仅在 5,280 条训练数据内拆出 1,056 条校准温度，然后重置原始头、用该折全部训练数据重新拟合，重载头后评估留出的 1,320 条。公开测试集未参与五折选型。开发五折用于比较多个配置，成绩可能偏乐观，不能推断正式 PK 已过 90%。原 `gpu_depth90` 的固定验证分数与本次五折口径不同。

配置见 [cv_marker.json](cv_marker.json)。冻结指定 Laya 编码器，使用两种选项顺序的正文均值、纯正文均值和选项位置差向量。相似度表示中语义部分占 65%，折内拟合的字符 TF-IDF 相似度占 35%。仅用训练样本建立参考库，Cholesky 分解后分块送入共享原生决策头，拟合评分层及截距。没有叠加独立分类器的预测。正式提交前仍需核对教师是否接受字符特征与训练参考库。各折损失、校准和摘要在 `results/cv5/marker/fold*/metrics.json`，头权重在同目录本地保存，参考库需从该折训练样本重建。

### 字符特征带来的变化

[去掉字符特征的对照](results/cv5/marker_no_lex/summary.json)保留相同的 Laya 视角、层集合、初始权重、训练参考库构建方法、折号和校准流程。加入字符特征后，五折平均宏 F1 增加 0.722 个百分点，五折均提升。6,600 条中改对 91 条、改错 50 条。合并折外预测的 ECE 从 0.00526 升至 0.00888。按本次优先考虑宏 F1 的目标，保留字符特征。

在每折的正负类内对同一批评论做 10,000 次配对自助重采样，完整方案相对传统基线和去掉字符特征的方案，宏 F1 增量的 95% 区间分别为 +1.612 至 +3.211 和 +0.320 至 +1.132 个百分点。完整方案自身的均值区间为 89.301% 至 90.836%，包含 90%。这些区间固定已有预测，只反映样本波动，未计入重新训练、配置筛选和正式数据变化的影响。

### 本机离线预测与迁移

全量模型在 [results/gpu_cv_marker_refit/](results/gpu_cv_marker_refit/) 下。先用 5,280 条拟合、1,320 条校准，得到温度 1.16946，再从原始快照重置决策头，用全部 6,600 条开发评论重新拟合。加权交叉熵含正则项的训练目标从 0.21772 降到 0.12178，编码器摘要保持一致。重载后抽查 8 条训练评论，缓存与实时编码的最大分数差为 0.0000153。[训练记录](results/gpu_cv_marker_refit/metrics.json) 中的校准集指标来自重训前的内部划分，不能作为全量模型的独立评测。

另起进程，仅输入 id、review，12 条诊断句判对 11 条，6 组中 5 组两句都对。“下次来这里出差我会再住这家酒店。”仍被判为负评，置信度 66.30%。去掉 id 后逐条预测和打乱顺序批量预测，类别均与命令行一致，置信度最大差分别约为 0.00000348 和 0。[逐句预测](results/gpu_cv_marker_refit/probes.csv) · [离线复核](results/gpu_cv_marker_refit/replay.json)

部署需指定基础快照 `vendor/laya/`，以及同一运行目录的 `head.safetensors`、`references.safetensors`、`vocab.json`、`metrics.json` 四个文件（合计约 760 MiB）。保留项目的 Python 源码和依赖。安装 Git LFS 后，在仓库内执行 `git lfs pull` 获取参考库，完整文件大小为 735,538,504 字节。预测无需训练数据或 `vendor/cv5/` 缓存。复核脚本还读取 `config.json` 和诊断句的输入输出。

在项目根目录执行以下命令可复核现有模型。对其他评论使用 `predict` 并更换输入和输出路径，输入 CSV 必须有 `review` 列，可选 `id`。诊断句的真实标签只用于预测后的检查。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONUTF8='1'
Import-Csv -Encoding utf8 data/probes.csv | Select-Object id,review | Export-Csv -Encoding utf8 -NoTypeInformation vendor/probes_unlabelled.csv
.venv/Scripts/python decision.py predict --run gpu_cv_marker_refit --device cuda --input vendor/probes_unlabelled.csv --output results/gpu_cv_marker_refit/probes.csv
.venv/Scripts/python diagnose.py gpu_cv_marker_refit
.venv/Scripts/python verify_reference.py --run gpu_cv_marker_refit --device cuda
```

### 从头复现

如需在新机器复现，先准备基础快照和固定开发数据，再依次运行以下命令。新运行名对应的目录必须尚不存在。若只需重训全量模型，提取特征后可直接执行最后一条命令。只有文件完整的运行目录才可用于离线推理。

```powershell
.venv/Scripts/python cv_hotel.py
.venv/Scripts/python cv_features.py --prompts guest guest_flip text
.venv/Scripts/python cv_reference.py --config cv_marker.json --run marker_repro
.venv/Scripts/python cv_reference.py --config cv_marker.json --run marker_repro_no_lex --no-lex
.venv/Scripts/python cv_compare.py --run marker_repro_no_lex
.venv/Scripts/python cv_compare.py --run marker_repro --without-lex marker_repro_no_lex
.venv/Scripts/python cv_reference.py --config cv_marker.json --run gpu_cv_marker_repro --refit
```

## 2026-12-13 多层表示与共享决策头

按固定公开验证集宏平均 F1 选出的 [gpu_depth90](results/gpu_depth90/) 达到 90.185%，原开头复读版为 88.887%。验证准确率为 91.330%，负类召回为 90.984%，正类召回为 91.489%。相对原版，负评多判对 26 条，正评少判对 16 条。完整验证集去掉标签后经预测入口重新推理，1165 条 id、类别与置信度逐条复现。

| 公开测试复测，1165 条 | gpu_opening | gpu_depth90 |
| --- | ---: | ---: |
| 宏平均 F1 | 88.506% | 88.755% |
| 准确率 | 89.957% | 89.871% |
| 负类召回 | 86.376% | 92.643% |
| 正类召回 | 91.604% | 88.596% |
| ECE（15 箱） | 0.03727 | 0.01901 |
| 单条平均耗时 | 67.78 ms | 72.13 ms |

按未经四舍五入的分数计算，测试宏 F1 增加 0.250 个百分点，配对分层 bootstrap 的 95% 区间为 −1.120 至 +1.671 个百分点。新版多判对 23 条负评，少判对 24 条正评。验证集达到 90%，公开测试集仍低于 90%。同一份测试数据此前已多次用于开发复测。新模型在 6 组诊断中有 5 组两句全对，修正了“位置虽然方便，但我不会推荐这家酒店”，但把“下次来这里出差我会再住这家酒店”判成负评。[逐条对照](results/gpu_depth90/comparison.json) · [测试预测](results/gpu_depth90/test.csv) · [诊断结果](results/gpu_depth90/probes.json)

### 如何复现

使用相同基础快照、固定训练划分及上一轮 `gpu_opening` 的权重与温度。项目根目录下激活 Python 3.13 环境，执行以下命令。复现时使用新运行名，已有的 `gpu_depth90` 可直接用于推理。

```shell
python train_depth.py --source gpu_opening --run repro_depth90 --seed 42 --device cuda
python decision.py predict --run gpu_depth90 --device cuda --input data/probes.csv --output results/gpu_depth90/probes.csv
```

离线迁移需要基础快照、`decision.py`、`depth_head.py`、`hotel.py` 和同一运行目录中的三个文件 `head.safetensors`、`pooling.safetensors`、`metrics.json`。其中 pooling 文件只保存训练集各层特征均值及固定随机生成的层标识向量。预测只需评论文本，id 用来对齐输出。

### 模型和选型口径

使用冻结编码器第 6、12、16、20、22 层，对评论位置的隐藏状态做逐词层归一化，按评论有效长度及两种选项顺序取均值。对每层生成一对表示，在固定层标识向量上分别减去和加上归一化的评论表示。每对都通过同一个 Laya 原生决策头，取两个槽位的分数差，再对五层取平均。全文和开头也使用同一个决策头，按上轮的 60% 与 40% 合并。

原生评分层中选取输出权重绝对值最小的 10 个隐藏单元，每层一对。五对单元使用相反的斜率，共用层标识门控。通过带 L2 正则的最小二乘解析求解训练集残差，正则系数为 0.3。全部可学习参数沿用 Laya 原生头的张量名称和形状；相对源模型共改动 7700 个标量，分布于 `scorer.1.weight`、`scorer.1.bias` 和 `scorer.3.weight`。编码器摘要已复核。训练损失与各层参数见 [config.json](results/gpu_depth90/config.json)。

多层分数占 60%，原全文与开头分数占 40%。按验证集选取决策阈值 0.275，再拟合最终置信度温度。层集合、尺度、融合权重和阈值都经过验证集筛选。固定其余配置，按五折重拟合新增的校准参数，三次划分宏 F1 分别为 90.185%、90.081%、90.081%。该检查只覆盖校准环节。改变层标识向量的种子，在缓存上重新拟合原生评分层，42、43、44 分别为 90.185%、90.185%、89.231%。[验证集指标与阈值](results/gpu_depth90/metrics.json) · [种子复核](results/gpu_depth90/seed_check.json)

## 2026-12-13 宏 F1 92% 可行性实验

本轮以完整验证集宏 F1 选型，目标为 92%，单条耗时没有参与筛选。固定划分与上轮相同。八个新候选的逐条验证预测均按 id 对齐、重新计算宏 F1。最高的新候选为相似异类配对训练的 88.612%，现有 `gpu_opening` 为 88.887%。默认模型仍为 `gpu_opening`，公开测试沿用其已有的 88.506%，本轮没有给新候选做公开测试复测。[完整验证对照](results/f1_92_summary.json)

| 新实验 | 验证宏 F1 |
| --- | ---: |
| 随机异类配对加排序损失 | 88.424% |
| 相似异类配对加排序损失 | 88.612% |
| 在相似配对上加入训练集五折词级证据的注意力约束 | 88.342% |
| 在随机配对上加入软宏 F1 梯度 | 88.350% |
| 直接训练全文与开头的合并分数 | 88.383% |
| 将一条选项顺序改为原生真假命题，结合开头评分 | 87.720% |
| 原生决策头读取不同深度的冻结评论统计向量 | 86.802% |
| 区分明显与褒贬混合的描述，聚合为正负两类 | 85.865% |

相似配对与随机配对使用相同初始头、种子 47、学习率 2e-5、三轮训练及每轮 3725 个正负配对，两者的最佳检查点均为第 1 轮。相似度只在训练文本内计算。词级证据来自每条训练评论所在折之外拟合的字符模型，只用于训练时的注意力损失。四描述模型将两个正向描述的选项概率相加、两个负向描述的概率相加，监督信号仍为原始二分类标签。

复现配对实验可先运行 `python hotel.py training-agreement`，再运行 `python pair_train.py --run repro_rank --pairs similar --epochs 3`，随机对照改用 `--pairs random` 及新的运行名。多深度汇总实验由 `document_bank_trial.py` 单独运行；仅作为固定编码器表示的实验对照。

现有公开测试混淆矩阵对应正类 F1 92.590%、负类 F1 84.421%。在不新增误判的假设下，最有利的纠错分配也需要纠正至少 34 条，宏 F1 才能达到 92%；若同时要求准确率、两类召回严格超过仓库 TF-IDF 基线，至少需要纠正 37 条。两个模型在同一测试集上都错了 61 条，有 56 条由基线判对、当前 Laya 判错。逐条事后选中正确模型的 93.929% 只是两套预测的理想选择结果。验证集等权平均两者校准后的 logit 得到 88.730%，该诊断没有用于部署。[可行性计算](results/f1_92_feasibility.json) · [论文原表及口径对照](F1_REFERENCES.md)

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
git lfs install
git clone https://github.com/Kuroneko-avi/homework-xyc.git
cd homework-xyc
git lfs pull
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
