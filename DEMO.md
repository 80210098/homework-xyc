# 栖语 · 离线演示

与正式 PK 入口 `decision.py` 独立。使用已有 Python 3.13 环境和 `vendor/laya`，无额外依赖，无 CDN。Windows 在仓库根目录双击 `start_demo.bat`，加载并预热后自动打开浏览器。默认使用 `gpu_weighted`；仅监听 `http://127.0.0.1:18765`，关停用 Ctrl+C。端口占用可追加 `--port 18766`。

```powershell
.\start_demo.bat --run gpu_weighted --device cuda
# 或换用完整的参考库模型（事先完成 git lfs pull）
.\start_demo.bat --run gpu_cv_marker_refit --device cuda
# 不加载模型，仅回放仓库内 12 条已保存的预测
.\start_demo.bat --replay
```

一次仅需一条命令。GPU 训练中建议先用回放，或 `--device cpu` 运行默认模型。非 Windows 可用 `python demo.py` 加相同参数。`--run` 对应 `results` 下包含可部署权重及校准参数的目录，不是五折汇总目录。若模型加载失败不会自动降级为回放。

- 单条：点击示例或输入新评论。耗时为服务端单次模型评分时间，不包括加载和网页往返，不作正式计时。词表匹配不是模型解释。
- 句对：选择六组否定与转折样例，可修改两侧文本独立预测。回放模式只识别内置原句。
- 批量：选择可信 UTF-8 CSV（可用 `data/probes.csv`），必需 `review`，可选 `id`，不读取标签做预测。最多 2000 行、6 MB，逐条执行，完成后导出 `id,label,confidence`；ID 原样保留，作为文本导入表格。正式 PK 以教师格式为准。
