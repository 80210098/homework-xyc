from round2 import *
from safetensors.torch import load_file
from sklearn.metrics import f1_score
torch.set_num_threads(1)
rows,y,f=dataset()
tab=read(R/'summary.csv')
assert len(tab)==182
rank=lambda r:(float(r['mean']),-float(r['ece']))
winner=max(tab,key=rank)
print(winner,flush=True)
n=winner['name']
cfg=load(R/n/'config.json')
oof=read(R/n/'oof.csv')
assert [r['id'] for r in rows]==[r['id'] for r in oof]
z=np.array([float(r[winner['method']]) for r in oof])
b=(z>0).astype(int)
results={}
for a,key in orig.items():
    pred,_=cc.verify(key,rows,y,f)
    results[a]=dict(intervals=cc.paired_intervals(y,f,pred,b),corrected=int(sum((pred!=y)&(b==y))),broken=int(sum((pred==y)&(b!=y))))
report(R/'paired.json',results)
groups=read(D/'membership.csv')
assert [r['id'] for r in groups]==[r['id'] for r in rows]
stats=[]
for key in list(groups[0])[3:]:
    ix=np.array([bool(int(r[key])) for r in groups])
    m=metrics(z[ix],y[ix])
    stats.append(dict(group=key,n=m['n'],macro=m['macro_f1'],accuracy=m['accuracy'],neg=m['recall_neg_pos'][0],
        original_E02=f1_score(y[ix],pred[ix],average='macro'),fixed=int(sum(ix&(pred!=y)&(b==y))),broken=int(sum(ix&(pred==y)&(b!=y)))))
write(R/'groups.csv',stats)
write(R/'best_predictions.csv',[dict(id=r['id'],fold=f[i]+1,gold=y[i],label=b[i],confidence=expit(abs(z[i]))) for i,r in enumerate(rows)])
@torch.no_grad()
def live():
    model,tok,_=cv.load_checkpoint(str(cv.BASE))
    model.eval().requires_grad_(False)
    meta=load(R/n/'f0.json')
    assert cv.checksum(model.encoder.state_dict().items())==meta['encoder']
    delta=load_file(str(R/n/'f0.safetensors'))
    model.load_state_dict(delta,strict=False)
    feats=rp.cached_features(cfg,rows,tok,meta['encoder'])
    ix=np.flatnonzero(f!=0)
    dev=torch.device('cuda')
    pool=rp.ReferencePool(cfg,dev)
    pool.fit([x[ix] for x in feats],cv.subset(rows,ix))
    s=rp.ReferenceScorer.__new__(rp.ReferenceScorer)
    s.model,s.tok,s.device,s.config,s.pool,s.bias=model.to(dev),tok,dev,cfg,pool,meta['outer']['intercept']
    slope,offset=meta['cal'][winner['method']]
    ids=np.random.default_rng(42).choice(np.flatnonzero(f==0),33,replace=False)
    def score(i): return slope*s.predict([dict(review=rows[i]['review'])])[0]+offset
    score(ids[0])
    samples=[]
    for _ in range(3):
        torch.cuda.synchronize()
        start=time.perf_counter()
        values=np.array([score(i) for i in ids[1:]])
        torch.cuda.synchronize()
        samples.append((time.perf_counter()-start)*1000/32)
        assert np.array_equal(values>0,b[ids[1:]])
    report(R/'live.json',dict(name=n,method=winner['method'],samples=samples,mean=np.mean(samples),
           ids=[rows[i]['id'] for i in ids[1:]],logits=values.tolist(),max_delta=float(abs(values-z[ids[1:]]).max())))
    print(samples,np.mean(samples))
live()
