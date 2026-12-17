"""Recompute candidate groups and chart from verified OOF files."""
import re
from exp4070 import D,C,dataset,read,write,report,np,cv,load,cc
from sklearn.metrics import f1_score
neg='不|没|无|未|别|勿|并非|难以'
turn='但是|但|然而|不过|可是|却|只是|反而|美中不足|可惜|遗憾'
good='不错|很好|满意|方便|干净|舒服|舒适|热情|周到|很棒|值得|很大|挺好|便宜'
bad='太差|很差|不好|很小|太小|失望|不满|不便|不干净|不舒服|不推荐|不会再|不值|太贵|糟糕|脏|吵|简陋|陈旧'
def seq(a,b):
    return f'(?:{a}).{{0,50}}(?:{turn}).{{0,50}}(?:{b})'
rules={'显式否定':neg,'双重否定':'不得不|不能不|不是不|并非不|不会不|没有不|没法不|未尝不|无不|不无',
       '弱否定':'不太|不大|不怎么|不算|不够|不尽|不甚|没那么|谈不上|欠佳|一般般',
       '否定推荐或再次入住意愿':r'(?:不|没|再也不|绝不|无意|别|勿)[^，。！？,!?；;\s]{0,6}(?:推荐|再住|再来|再入住|再选择|再去|再订|再考虑|再光顾)',
       '先扬后抑':seq(good,bad),'先抑后扬':seq(bad,good),
       '局部否定':r'(?:房间|服务|早餐|卫生|设施|隔音|交通|位置|网络|空调|浴室|前台|床|价格)[^，。！？,!?；;\s]{0,6}(?:不|没|无|差|欠佳)',
       '否定与转折复合':f'(?=.*(?:{neg}))(?=.*(?:{turn}))'}
rows,y,f=dataset()
texts=[cv.guest_review(r['review']) for r in rows]
report(D/'rules.json',dict(preprocess='decision.guest_review',flags='re.S, search; compound match at start',patterns=rules))
groups={k:np.array([bool(re.compile(p,re.S).match(t) if k=='否定与转折复合' else re.search(p,t,re.S)) for t in texts]) for k,p in rules.items()}
write(D/'membership.csv',[dict(id=r['id'],label=y[i],fold=f[i]+1,**{k:int(m[i]) for k,m in groups.items()}) for i,r in enumerate(rows)])
runs=read(D/'summary.csv')
assert len(runs)==15 and all(r['status']=='complete' for r in runs)
stats=[]
cases=[]
preds={}
for run in ['tfidf']+[r['experiment_name'] for r in runs]:
    p,_=cc.verify(run,rows,y,f)
    preds[run]=p
    table=read(C/run/'oof.csv')
    assert [r['id'] for r in table]==[r['id'] for r in rows]
    for k,m in groups.items():
        a,b=y[m],p[m]
        stats.append(dict(run=run,group=k,n=len(a),n_neg=sum(a==0),negative_ratio=np.mean(a==0),
            positive_ratio=np.mean(a==1),macro_f1=f1_score(a,b,labels=[0,1],average='macro',zero_division=0),
            accuracy=np.mean(a==b),negative_recall=np.mean(b[a==0]==0) if (a==0).any() else ''))
        for i in sorted(np.flatnonzero(m&(p!=y)),key=lambda i:-float(table[i]['confidence']))[:3]:
            cases.append(dict(run=run,group=k,id=rows[i]['id'],fold=f[i]+1,gold=y[i],prediction=p[i],
                confidence=table[i]['confidence'],review=texts[i]))
write(D/'groups.csv',stats)
write(D/'errors.csv',cases)
best=max(runs,key=lambda r:float(r['mean_macro_f1']))
a,b=preds['exp4070_marker'],preds[best['experiment_name']]
report(D/'best_vs_marker.json',dict(best=best['experiment_name'],fixed=int(sum((a!=y)&(b==y))),
    broken=int(sum((a==y)&(b!=y))),intervals=cc.paired_intervals(y,f,a,b)))
points=sorted((float(r['lex_weight']),100*float(r['mean_macro_f1'])) for r in runs[:9])
lo=np.floor(min(y for x,y in points)*4)/4-.25
hi=np.ceil(max(y for x,y in points)*4)/4+.25
def Y(y): return 310-240*(y-lo)/(hi-lo)
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="385" font-family="Microsoft YaHei, sans-serif" fill="#163749"><rect width="100%" height="100%" fill="#f6fafb"/><text x="34" y="37" font-size="21" font-weight="bold">字符相似度权重与五折平均 Macro-F1 (%)</text>']
for t in np.arange(lo,hi+.01,.25):
    svg.append(f'<path d="M80 {Y(t)}H913" stroke="#d7e4ea"/><text x="22" y="{Y(t)+5}">{t:.2f}</text>')
coords=' '.join(f'{90+x*1560},{Y(y)}' for x,y in points)
svg.append(f'<polyline fill="none" stroke="#087976" stroke-width="3" points="{coords}"/>')
for x,y0 in points:
    u=90+x*1560
    color='#bb481c' if y0==max(t for _,t in points) else '#087976'
    svg.append(f'<g text-anchor="middle"><circle cx="{u}" cy="{Y(y0)}" r="5" fill="{color}"/><text x="{u}" y="{Y(y0)-13}" fill="{color}">{y0:.3f}</text><text x="{u}" y="340">{x:.0%}</text></g>')
(D/'lex.svg').write_text(''.join(svg)+'</svg>',encoding='utf8')
print(best)
for s in stats:
    if s['run']==best['experiment_name']:print(s['group'],s['n'],round(s['macro_f1'],4))
