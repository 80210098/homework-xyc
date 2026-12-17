"""Serial, fold-resumable second round. Run from repository root."""
from exp4070 import *
import reference_head as rh
from scipy.special import expit,logit
from scipy.optimize import minimize
from safetensors.torch import save_file
from types import FunctionType
R=Path('results/exp4070_round2')
M,E='Marker','E02'
orig={M:'exp4070_marker',E:'exp4070_E02'}
def make(arch,e=.56,p=.06,w=None):
    v=default if arch==M else ([.52941176,0,.47058824] if w is None else [w,0,round(1-w,8)])
    return dict(config(.35,v),class_exponent=e,penalty=p)

def calibrate(raw,y,train,e):
    def obj(t):
        z=t[0]*raw+t[1]
        d=expit(z)-y
        return np.logaddexp(0,(1-2*y)*z).sum(),np.array([d@raw,d.sum()])
    fit=minimize(obj,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(1e-6,None),(None,None)])
    assert fit.success
    return dict(raw=[1.,0.],temperature=[1/cv.temperature(raw,y),0.],platt=fit.x.tolist(),
                prior=[1.,float(e*np.log(train.sum()/(len(train)-train.sum())))])
def folder(n): return R/n
def run_group(configs):
    assert len({str(c['views']) for c in configs.values()})==1
    cfg=next(iter(configs.values()))
    for n,c in configs.items(): fixed(folder(n)/'config.json',c)
    feats=None
    for k in range(5):
        pending={n:c for n,c in configs.items() if not (folder(n)/f'f{k}.json').exists()}
        if not pending: continue
        assert space()>3*2**30
        t=time.perf_counter()
        if feats is None: feats=rp.cached_features(cfg,rows,tok,enc)
        tr=np.flatnonzero(f!=k)
        held=np.flatnonzero(f==k)
        inner,cal=train_test_split(tr,test_size=.2,random_state=42,stratify=y[tr])
        assert len(np.unique(np.r_[inner,cal,held]))==6600
        info={n:{} for n in pending}
        for ix,jx,stage in [(inner,cal,'inner'),(tr,held,'outer')]:
            model.load_state_dict(pristine,strict=False)
            pool=rp.ReferencePool(cfg,dev)
            basis=pool.fit([x[ix] for x in feats],cv.subset(rows,ix))
            xx=pool.transform([x[jx] for x in feats],cv.subset(rows,jx))
            labels=torch.tensor(y[ix],device=dev,dtype=torch.float32)
            states=rh.forward_slots(model,basis,True)
            hidden=rh.forward_slots(model,xx,True)
            # Only scorer[1:] changes. Reuse its frozen inputs for identical training subsets.
            fitfn=FunctionType(rh.fit_scorer.__wrapped__.__code__,dict(vars(rh),forward_slots=lambda *a,**kw:states))
            for n,c in pending.items():
                model.load_state_dict(pristine,strict=False)
                fit=fitfn(model,basis,labels,c['penalty'],c['class_exponent'])
                h=model.scorer[1:](hidden).squeeze(-1)
                z=(h[:,1::2]-h[:,::2]).mean(1)+fit['intercept']
                check=rh.forward_slots(model,xx[:8])+fit['intercept']
                torch.testing.assert_close(z[:8],check,atol=.001,rtol=.0001)
                raw=z.cpu().double().numpy()
                assert np.isfinite(raw).all()
                info[n][stage]=fit
                if stage=='inner':
                    info[n]['cal']=calibrate(raw,y[cal],y[tr],c['class_exponent'])
                    info[n]['inner_logits']=raw.tolist()
                else:
                    info[n]['raw']=raw.tolist()
                    delta={key:val.cpu().contiguous() for key,val in cv.head(model).items() if not torch.equal(val,pristine[key])}
                    assert set(delta)=={'scorer.1.weight','scorer.1.bias','scorer.3.weight'}
                    path=folder(n)/f'f{k}.safetensors'
                    save_file(delta,str(path))
                    info[n]['sha']=digest(path)
            del pool,basis,xx,hidden,states,fitfn
        assert cv.checksum(model.encoder.state_dict().items())==enc
        sec=time.perf_counter()-t
        for n in pending:
            record=dict(**info[n],encoder=enc,fold=k+1,shared_seconds=sec,group_size=len(pending))
            tmp=folder(n)/f'f{k}.tmp'
            report(tmp,record)
            tmp.replace(folder(n)/f'f{k}.json')
        print(list(pending)[0],len(pending),k+1,round(sec,2),flush=True)

def evaluate(n,c):
    out={}
    if n in orig:
        path=C/orig[n]
        cc.verify(orig[n],rows,y,f)
        assert load(path/'config.json')['reference_pool']==c
        tab=read(path/'oof.csv')
        assert [r['id'] for r in tab]==[r['id'] for r in rows]
        out['temperature']=np.array([(2*int(r['label'])-1)*logit(float(r['confidence'])) for r in tab])
    else:
        for k in range(5):
            d=load(folder(n)/f'f{k}.json')
            assert d['encoder']==enc and d['sha']==digest(folder(n)/f'f{k}.safetensors')
            for method,(a,b) in d['cal'].items():
                out.setdefault(method,np.full(len(y),np.nan))[f==k]=a*np.array(d['raw'])+b
    res=[]
    for method,z in out.items():
        assert np.isfinite(z).all()
        m=metrics(z,y)
        vals=[metrics(z[f==k],y[f==k])['macro_f1'] for k in range(5)]
        res.append(dict(name=n,arch=n.split('_')[0],method=method,exponent=c['class_exponent'],penalty=c['penalty'],
                        weight=c['views'][0]['weight'],mean=np.mean(vals),sd=np.std(vals,ddof=1),
                        pooled=m['macro_f1'],accuracy=m['accuracy'],neg=m['recall_neg_pos'][0],pos=m['recall_neg_pos'][1],
                        ece=m['ece15'],nll=np.logaddexp(0,(1-2*y)*z).mean(),**{f'fold{i+1}':v for i,v in enumerate(vals)}))
    if n not in orig and not (folder(n)/'oof.csv').exists():
        write(folder(n)/'oof.csv',[dict(id=r['id'],fold=f[i]+1,**{key:z[i] for key,z in out.items()}) for i,r in enumerate(rows)])
    return res

@torch.no_grad()
def main():
    global rows,y,f,model,tok,enc,dev,pristine
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rows,y,f=preflight()
    assert load(D/'cache.json')=={p:digest(CACHE/p/'features.npy') for p in rp.prompts(base)}
    dev=torch.device('cuda')
    model,tok,_=cv.load_checkpoint(str(cv.BASE))
    model.to(dev).requires_grad_(False).eval()
    enc=cv.checksum(model.encoder.state_dict().items())
    assert enc==load(D/'environment.json')['encoder']
    pristine={k:v.clone() for k,v in cv.head(model).items()}
    fixed(R/'environment.json',dict(env=load(D/'environment.json'),cache=load(D/'cache.json')))
    configs={}
    results=[]
    def add(group):
        assert not any(c in configs.values() for c in group.values())
        run_group(group)
        configs.update(group)
        for n,c in group.items(): results.extend(evaluate(n,c))
        write(R/'summary.csv',results)
        print('completed',len(configs),max(r['mean'] for r in results),flush=True)
    for a in orig:
        configs[a]=make(a)
        results.extend(evaluate(a,configs[a]))
        g={f'{a}_c{e}':make(a,e) for e in [0,.25,.4,.5,.65,.75,1]}
        g.update({f'{a}_p{p}':make(a,p=p) for p in [.005,.01,.03,.1,.15,.2,.3]})
        add(g)
    for i in range(1,10): add({f'E02_w{i}':make(E,w=i/10)})
    for a in orig:
        def top(key):
            return sorted([r for r in results if r['method']=='temperature' and r['name'].startswith(a+'_'+key)],key=lambda r:(-r['mean'],r['ece']))[:2]
        w=None if a==M else max([r for r in results if r['method']=='temperature' and (r['name']==E or r['name'].startswith('E02_w'))],key=lambda r:r['mean'])['weight']
        g={f'{a}_mix{i}{j}':make(a,u['exponent'],v['penalty'],w) for i,u in enumerate(top('c')) for j,v in enumerate(top('p'))}
        add(g)
    print('done',torch.cuda.max_memory_allocated())

if __name__=='__main__':
    R.mkdir(exist_ok=True)
    try: main()
    except Exception:
        with (R/'failures.log').open('a') as log: traceback.print_exc(file=log)
        raise
