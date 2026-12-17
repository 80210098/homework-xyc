from exp4070 import *
r=read(D/'summary.csv')
assert len(r)==15 and all(a['status']=='complete' for a in r)
def table(items):
    lines=['|配置|三视角权重|字符权重|五折均值 %|折间 SD（百分点）|合并 F1 %|负召回 %|正召回 %|ECE15|训练评估秒|单条 ms|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in items:
        v='/'.join(f'{x:.4g}' for x in json.loads(a['view_weights']))
        vals=[float(a[k])*100 for k in ['mean_macro_f1','std_macro_f1','pooled_oof_macro_f1','negative_recall','positive_recall']]
        lines.append('|'+a['experiment_name'][8:]+'|'+v+'|'+a['lex_weight']+'|'+'|'.join(f'{x:.3f}' for x in vals)+f"|{float(a['ece15']):.5f}|{float(a['train_time']):.2f}|{float(a['inference_ms']):.2f}|")
    return '\n'.join(lines)
groups=[]
for a in read(D/'groups.csv'):
    if a['run']=='exp4070_marker':
        groups.append('|'+a['group']+'|'+a['n']+'|'+'|'.join(f'{float(a[k]):.2%}' for k in ['negative_ratio','macro_f1','accuracy','negative_recall'])+'|')
names=[C/a['experiment_name'] for a in r]
assert all(load(p/'latency.json')['label_matches']==32 for p in names)
peak=max(load(p/'timing.json')['peak_bytes'] for p in names)/2**30
size=sum(p.stat().st_size for folder in [CACHE,D,*names] for p in folder.rglob('*') if p.is_file())/2**30
print(size,peak)
rows,y,f=dataset()
a,_=cc.verify(names[0].name,rows,y,f)
b,_=cc.verify(names[9].name,rows,y,f)
ci=cc.paired_intervals(y,f,a,b)[1]
print(ci)
doc=f"""# RTX 4070 Laptop 酒店情感分类五折实验

2026-12-13 · 532e130 · 开发选型 · 15 组配置，75 个外层折

**原版 marker（E01）平均宏 F1 最高，E02 更适合优先验证效率。** E02 去掉纯正文输入，平均宏 F1 仅低 0.057 个百分点，实测单条耗时下降 {(1-float(r[9]['inference_ms'])/float(r[0]['inference_ms'])):.1%}。按折和类别分层的 10,000 次配对重采样给出 E02 减 E01 的 95% 区间为 {100*ci[0]:+.3f} 至 {100*ci[1]:+.3f} 个百分点。区间仅反映固定预测的样本波动，不含重新训练和多配置筛选。不能据此认定两者等效。

## 环境与复现

Windows，RTX 4070 Laptop 8GB，Python 3.13.17，PyTorch 2.9.1+cu128，laya 0.4.12，Laya-Multilingual 322M 快照 1720e3e。基础权重和 LFS 参考库校验通过。[版本与摘要]({D}/environment.json) · [训练及留出 ID]({D}/splits.json)

种子 42，原始 5435 加 1165 条按固定折号分层。每折 4224 条初拟合、1056 条校准温度，重置基础头后以 5280 条重新拟合，在 1320 条留出评论上评分。三部分无交叉，每条仅留出一次。仅共享冻结编码器的无标签逐条特征。词表、IDF、中心、参考库、核分解随每次拟合重建。各折检查编码器摘要、头重载与输出。未评测公开测试集，未全量重训。

- A01 复用原机验证集分数，复算原始提示、住客提示、双顺序、开头复读宏 F1 分别为 62.709%、71.633%、67.561%、68.054%。仅适用于未微调模型。[原记录]({A}/comparison.json)
- A02 重核 TF-IDF 五折 ID、折号及分数，平均 87.684%。
- A03 与 A04 本机重新训练，平均 90.081% 与 89.358%，均与作者记录一致。原版各折为 90.022%、91.084%、89.107%、90.409%、89.781%。
- A05 复用同提交同机器的 [verify_reference 离线验证](results/audit4070_532e130/replay.json)。作者全量模型 12 句对 11 句，6 对中 5 对全对，预热后 114.24 ms。此值仅对应诊断句。

## 字符权重

{table(sorted(r[:9],key=lambda a:float(a['lex_weight'])))}

![字符权重趋势]({D}/lex.svg)

35% 比无字符组平均提高 0.722 个百分点，改对 91 条、改错 50 条，五折均提升。配对区间为 +0.320 至 +1.132 个百分点。ECE 同时升高。30% 与 35% 仅差 0.009 个百分点，40% 至 50% 逐步回落。没有证据支持继续单向增大字符权重。

## 视角消融

三列依次表示双顺序正文均值、纯正文均值、选项位置差。marker 即 E01，表中权重为简写。零权重视角已从配置删除。所有组 penalty 为 0.06，class_exponent 为 0.56。

{table([r[0],*r[9:]])}

E02、E05、E06 只编码 guest 和 guest_flip。E03、E04 仍需三路输入。去掉选项差的 E03 降幅最大。E06 实测最快，E05 校准误差最低。E07 的均值也超过 90%，但没有减少输入次数。

## 资源与计时

三路缓存只提取一次，用时 287.95 秒。五折程序合计 {sum(float(a['train_time']) for a in r):.2f} 秒，含加载、折内校准、训练、保存重载与折外评分，不含单独测速及专项分析。训练阶段 PyTorch 分配峰值最高 {peak:.2f} GiB。缓存、批次记录和折目录共约 {size:.2f} GiB。

每组加载第一折头，按其 5280 条训练数据重建参考库。种子 42 抽同一批留出评论，预热 1 条后逐条测 32 条，含分词、实时编码、参考相似度与决策头，不含载入、建库和写盘。480 次类别核对全部一致。单次小样本计时可能受功耗影响，不能代表 6600 条全量部署延迟。

## 否定与转折候选组

使用 E01 的合并折外预测。规则在清理后的文本上匹配，可重叠，未经人工语义审核。负类比例的补数为正类比例。

|候选组|条数|负类占比|宏 F1|准确率|负类召回|
|---|---:|---:|---:|---:|---:|
{chr(10).join(groups)}

先扬后抑与否定再住意愿值得优先核阅。规则可能把“不错”计入否定，将不同对象的褒贬误判为转折，双重否定样本较少。按置信度选出的错例用于排查，不代表组内随机样本。

[规则]({D}/rules.json) · [全体样本分组]({D}/membership.csv) · [各配置分组指标]({D}/groups.csv) · [高置信错例]({D}/errors.csv)

## 合规边界与下一轮

本批按指定参考方案开展研究。冻结编码器且只改动原生评分层的模型张量，但作者求解器还用训练标签拟合头外截距，实际分类时会加上该值。严格只训练原生头时存在冲突。去掉字符仍保留截距与逐样本参考库。人工构造输入位置、参考库和字符特征均需教师确认。所有方案均不直接作为正式 PK 提交。

建议下一轮优先验证严格原生头、无外置截距和参考库的对照，人工核阅转折及再住意愿错例。对 E01/E02 在固定功耗下多轮交错测速。若需无偏评价，使用嵌套验证或教师独立数据。

## 本地复跑

在当前项目虚拟环境先运行 cv_features.py --prompts guest guest_flip text，再运行 exp4070.py，最后运行 exp4070_analysis.py。缓存命中会跳过编码。批量管理按配置续跑，未完成的训练目录改名保留后重新跑该配置，不支持折内续训。每折头和指标位于 results/cv5/exp4070_*/fold*/，参考库按需重建。NLL 使用校准后的折外真类概率，最低截为 1e-15。

[汇总 CSV]({D}/summary.csv) · [实验目录]({D}/) · [批量管理](exp4070.py) · [专项分析](exp4070_analysis.py)
"""
with open('EXPERIMENT_4070_REPORT.md','x',encoding='utf8') as file: file.write(doc)
