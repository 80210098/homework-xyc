# PK 工具箱源码

现场使用已展开的本机离线包，详见 [操作卡](00_使用说明.txt)。Git 仓库不包含 Windows 运行环境、基础模型或现场数据。

从源码部署时，在本目录准备以下内容。

1. 将含 Python 3.13、PyTorch 2.9.1 和 requirements.txt 所列依赖的 Windows 运行环境放入 runtime，确保存在 runtime/python.exe。Excel 依赖在 wheels 中。
2. 将 Laya-Multilingual 322M 快照 1720e3e 放入 vendor/laya。将仓库根目录 results/full 下的 head.safetensors 和 metrics.json 原样复制到本目录的 results/full，保留原始字节和换行。可从本机离线包直接复制以上目录。
3. 运行 01 环境自检，核对 weights.json 中的摘要。再按操作卡导入教师文件。

默认使用原生头。E02 需要教师许可。严禁上传教师数据、运行记录和预测。服务器入口见 [说明](服务器入口.txt)。
