# RTX 4070 实验与 PK 推理归档

在 [第二轮汇总](results/exp4070_round2/summary.csv) 中，按五折平均 Macro-F1 排序，E02_p0.03 的原始分数与温度缩放并列第一（90.161%）。温度缩放把开发集 ECE-15 从 0.02397 降到 0.00730。此分数来自每条评论只由对应留出折模型预测的开发评估。正式推理用五个模型的平均概率，仓库不含教师测试集的评测成绩。

| 内容 | 入口 |
| --- | --- |
| 原版基线、字符权重及视角消融 | [第一轮报告](EXPERIMENT_4070_REPORT.md) · [批量实验](exp4070.py) |
| 参数、校准、分群与配对比较 | [第二轮报告](results/exp4070_round2/EXPERIMENT_4070_ROUND2.md) · [实验脚本](round2.py) |
| 双顺序编码、延迟与分句对照 | [部署演练](results/pk_final/PK_REPORT.md) |
| 正式推理代码 | [五折集成](predict_e02.py) · [未微调基线](PK工具箱/predict.py) |
| 选用的五个折头与各自的温度系数 | [E02_p0.03](results/exp4070_round2/E02_p0.03/) |

## 在另一台 CUDA 机器上运行

从仓库根目录运行。按 [环境交接](HANDOFF.md) 准备 Python 3.13、PyTorch、laya 0.4.12 和 Laya-Multilingual 322M 的本地快照 `1720e3e`，放入 `vendor/laya`。训练时的依赖版本和摘要见 [环境记录](results/exp4070_round2/environment.json)。本机运行环境和可重新生成的编码器特征缓存留在本地。脚本使用 CUDA，Mac 可查阅实验材料，不能直接按下列命令运行 CUDA 推理。

以下用公开演示样例跑通接口。第一次需要提取两个提示顺序的冻结特征，已有对应缓存时可跳过第一行。每次预测指定新的输出目录。

```powershell
python cv_features.py --prompts guest guest_flip
python predict_e02.py --topic 1 --input PK_rehearsal/input.csv --output PK工具箱/预测结果/E02_demo/output.csv --batch_size 1 --device cuda
```

推理脚本验证五个折头的 SHA-256、编码器和固定折号。各折只使用其对应的 5,280 条公开开发集训练评论重建参考库，加载已保存的评分层参数、截距和温度系数。对同一条新评论共享两种问题顺序的编码结果，分别计算每折的正面概率并等权平均。输入需有 `id,review` 两列。输出为 `output.csv` 和 `output.csv.meta.json`，包内不含输入评论或权重。计时将重建参考库计入加载阶段。

教师文件、正式预测与提交包、现场日志及运行记录保留在本机。仓库中实验结果目录的样例、折外预测和演练日志来自公开数据。原生头演练与 E02 推理是两条独立路径。
