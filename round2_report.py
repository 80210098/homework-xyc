from pathlib import Path
import csv,json,statistics as st
R=Path('results/exp4070_round2')
def read(p):
    with (R/p).open(encoding='utf8') as f:return list(csv.DictReader(f))
t=read('summary.csv')
s=[a for a in t if a['method']=='temperature']
assert len(s)==47
def select(prefix,key,arch):
    return sorted([a for a in s if a['name'].startswith(arch+'_'+prefix) or (prefix!='w' and a['name']==arch)],key=lambda a:float(a[key]))
def table(rows):
    z=['|配置|校准|指数|正则|首视角|五折 F1 %|合并 F1 %|负召回 %|ECE|NLL|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in rows:
        z.append('|'+'|'.join([a[k] for k in ['name','method','exponent','penalty','weight']]+[f'{100*float(a[k]):.3f}' for k in ['mean','pooled','neg']]+[f'{float(a[k]):.5f}' for k in ['ece','nll']])+'|')
    return '\n'.join(z)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="865" font-family="Microsoft YaHei,sans-serif" fill="#18354a"><rect width="100%" height="100%" fill="#f7fafc"/><text x="45" y="35" font-size="21" font-weight="bold">五折平均 Macro-F1（%）</text><text x="595" y="35" fill="#087969">● E02</text><text x="705" y="35" fill="#bc5425">● Marker</text>']
details=''
for i,(pref,key,title) in enumerate([('c','exponent','类别指数'),('p','penalty','正则系数'),('w','weight','E02 正文均值权重')]):
    y=78+i*267
    svg.append(f'<text x="45" y="{y}" font-weight="bold">{title} · 按候选值等距排列</text>')
    curves=[select(pref,key,a) for a in (['E02'] if i==2 else ['E02','Marker'])]
    data=sum(curves,[])
    details+='\n### '+title+'\n\n'+table(data)+'\n'
    lo=min(float(a['mean'])*100 for a in data)-.08
    hi=90.3
    for k in range(5):
        h=y+25+42*k
        svg.append(f'<text x="18" y="{h+5}">{hi-(hi-lo)*k/4:.2f}</text><path d="M80 {h}H895" stroke="#cdd9df"/>')
    for line,color in zip(curves,['#087969','#bc5425']):
        pts=[]
        for j,a in enumerate(line):
            x=90+790*j/(len(line)-1)
            v=y+25+168*(hi-float(a['mean'])*100)/(hi-lo)
            pts.append(f'{x},{v}')
            svg.append(f'<circle cx="{x}" cy="{v}" r="4" fill="{color}"/>')
            if line is curves[0]:svg.append(f'<text x="{x}" y="{y+220}" text-anchor="middle">{a[key]}</text>')
        svg.append(f'<polyline points="{" ".join(pts)}" stroke="{color}" stroke-width="2" fill="none"/>')
(R/'sweep.svg').write_text(''.join(svg)+'</svg>',encoding='utf8')
g='\n'.join('|'+a['group']+'|'+a['n']+'|'+ '|'.join(f'{float(a[k]):.2%}' for k in ['original_E02','macro','neg'])+'|' for a in read('groups.csv'))
agg=[]
for method in ['raw','temperature','platt','prior']:
    a=[r for r in t if r['method']==method and '_' in r['name']]
    assert len(a)==45
    agg.append('|'+method+'|'+'|'.join(f'{st.mean(float(r[k]) for r in a):.5f}' for k in ['mean','ece','nll'])+'|')
summary='本轮复用冻结的 Laya 编码器缓存和固定五折，新增 45 组参数配置，共完成 225 个外层折。E02 将正则系数从 0.06 调至 0.03 后，五折平均宏 F1 由 90.023% 提高至 90.161%，温度缩放后 ECE 为 0.00730。配对区间包含零，提升仍需独立数据验证。双顺序合批将本轮单条耗时从 169.72 毫秒降到 113.97 毫秒，尚未达到 90.3% 和 80 毫秒目标。下一步优先排查推理耗时波动，并人工复核先扬后抑错例。全程未用公开测试集调参。'
(R/'progress.txt').write_text(summary,encoding='utf8')
report=f"""# 第二轮实验报告 · Marker 与 E02

## 项目进度汇报

{summary}

## 设计与审计

提交 532e130，RTX 4070 Laptop，Python 3.13.17、Torch 2.9.1+cu128、Laya 0.4.12、1720e3e。复核三份缓存哈希、固定折号与训练数据摘要。6600 条开发样本，种子 42，每折 4224 条拟合、1056 条校准、1320 条留出，外层重新用 5280 条拟合。每次语义中心、字符词表、IDF 和参考核仅从对应训练部分构建。只在同一折、同一子集和相同视角下复用冻结评分层输入。每组抽查原生头计算，每折验证编码器摘要。字符权重固定 0.35。

基线 Marker 视角 45/15/40，E02 视角 52.941176/0/47.058824，默认类别指数 0.56、正则 0.06。复用第一轮两个默认点，旧记录缺内部校准 logits，未重新训练。新训练 28 个单变量点、9 个权重点、8 个组合点。按温度缩放平均 F1 对两个非默认指数和两个非默认正则值分别排序交叉，E02 组合取扫描最优的 0.6/0.4。选择以五折均值优先，同分取较低 ECE。多配置选型有乐观偏差。

## 主要结果

最佳 E02 沿用默认双视角与指数，仅减小正则系数。五折宏 F1 依次为 89.740%、91.154%、89.665%、90.653%、89.591%，样本标准差 0.703 个百分点，合并准确率 91.470%，正类召回 93.324%。距 90.3% 还差 0.139 个百分点。Marker 最优组合为指数 0.5、正则 0.005。八组组合均未超过 E02 单变量最优值。

![单因素扫描](sweep.svg)

{details}

### 参数组合

{table([a for a in s if 'mix' in a['name']])}

## 校准比较

最佳配置按相同折外样本比较。温度缩放最小化折内 NLL，Platt 拟合正斜率和截距。先验修正采用训练折类别加权的逆修正，在原始正向分数上加类别指数乘以正负样本数比值的自然对数。只使用外层训练标签确定先验。Platt 的 ECE 更低，但分类边界变化导致宏 F1 下降。

{table([a for a in t if a['name']=='E02_p0.03'])}

45 组新训练配置等权平均，以下均用小数。

|方法|五折 F1|ECE|NLL|
|---|---:|---:|---:|
{chr(10).join(agg)}

## 配对验证与实时测速

按折、真实类别分层配对重采样 10000 次。较原 E02 改对 18 条、改错 9 条，差值 +0.137 个百分点，95% 区间 −0.039 至 +0.318。较 Marker 改对 24 条、改错 18 条，差值 +0.080 个百分点，区间 −0.139 至 +0.301。均未计入选型、重新训练波动。

第一折头和训练参考库，沿用第一轮 32 条留出评论，预热一条后逐条实时分词、编码和评分。标准路径三次均值分别为 170.66、168.30、170.19 ms，双顺序合批为 114.24、114.41、113.25 ms。两路径各 96 次类别与对应折外记录一致。未测全量部署，未锁定功耗。第一轮原 E02 单轮为 78.33 ms，本轮环境下速度下降原因未确认，不能归因于正则变化。建议下一轮同场交替复测旧头和新头并记录功耗、频率与占用。

## 自动候选组

复用第一轮规则和 ID，允许重叠，未经人工语义审核。先扬后抑仍最弱，弱否定改对四条且无新增误判。

|组别|样本|原 E02 F1|本轮 F1|负召回|
|---|---:|---:|---:|---:|
{g}

## 文件与复现

[完整汇总](summary.csv) · [配对结果](paired.json) · [标准测速](live.json) · [合批测速](joint.json) · [最佳折外预测](best_predictions.csv) · [运行日志](../../round2.log)

根目录依次运行 round2.py、round2_check.py、round2_fast.py、round2_report.py。管理脚本按配置和折续跑，f0 至 f4 保存相对快照改变的评分层张量及校准信息，oof.csv 各方法列为带符号分数。各折 shared_seconds 为共享组计时，不应按配置相加。没有进行全量重训。字符特征、训练参考库、监督截距与 Platt 参数仍需课程许可，本轮仅作研究。建议另做严格原生头对照并用教师独立数据验证。
"""
(R/'EXPERIMENT_4070_ROUND2.md').write_text(report,encoding='utf8')
print(agg)
