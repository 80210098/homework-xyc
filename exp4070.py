"""Run with --first for the smoke gate, then without arguments to resume."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import time, sys, json, traceback, contextlib, subprocess, shutil, gc
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version
import numpy as np
import torch
import cv_reference as cv, cv_compare as cc, reference_pool as rp
from cv_hotel import dataset, CV_ROOT as C, CACHE
from hotel import report, read, write, metrics
from reference_pool import digest
from sklearn.model_selection import train_test_split

D=Path('results/exp4070_532e130')
A=Path('results/base4070_20261213_173433')
def load(p): return json.loads(p.read_text(encoding='utf8'))
def space(): return shutil.disk_usage('.').free
def fixed(p,v):
    if p.exists():
        if load(p)!=v: raise ValueError(f'Mismatch {p}')
    else: report(p,v)

base=load(Path('cv_marker.json'))
default=[.45,.15,.40]
specs=[('marker',.35,default),('marker_no_lex',0.,default)]
specs += [(f'lex{w}',w/100,default) for w in [10,20,25,30,40,45,50]]
specs += [(f'E0{i}',.35,v) for i,v in enumerate([[.52941176,0,.47058824],[.75,.25,0],
    [0,.27272727,.72727273],[1,0,0],[0,0,1],[1/3]*3],2)]
def config(w,v):
    return dict(base,lex_weight=w,views=[dict(view,weight=t) for view,t in zip(base['views'],v) if t])

def preflight():
    D.mkdir(exist_ok=True)
    git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert git.startswith('532e130') and version('laya')=='0.4.12'
    rows,y,f=dataset()
    assert len(rows)==6600
    protocol=load(C/'protocol.json')
    splits=[]
    for k in range(5):
        train=np.flatnonzero(f!=k)
        inner,cal=train_test_split(train,test_size=.2,random_state=42,stratify=y[train])
        held=np.flatnonzero(f==k)
        assert [len(inner),len(cal),len(held)]==[4224,1056,1320]
        assert np.array_equal(np.sort(np.r_[inner,cal,held]),np.arange(6600))
        splits.append({key:[rows[i]['id'] for i in ix] for key,ix in zip(['inner','cal','held'],[inner,cal,held])})
    fixed(D/'splits.json',splits)
    runtime=load(A/'runtime.json')
    assert runtime['weights']==digest(cv.BASE/'model.safetensors')=='9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204'
    assert runtime['sha256']['valid.csv']==protocol['split_sha256']['valid']
    assert all(version(k)==v for k,v in runtime['packages'].items())
    valid=read('data/valid.csv')
    for name in ['original','guest','dual','opening']:
        scores=np.load(A/(name+'.npy'))
        assert metrics(scores,np.array([int(r['label']) for r in valid]))==load(A/(name+'.metrics.json'))['uncalibrated']
    _,b=cc.verify('tfidf',rows,y,f)
    ref=load(cv.OUT/'gpu_cv_marker_refit/metrics.json')
    for name,h in ref['sha256'].items(): assert digest(cv.OUT/'gpu_cv_marker_refit'/name)==h
    files=[Path(p) for p in ['cv_features.py','cv_hotel.py','decision.py','cv_reference.py','reference_pool.py','reference_head.py','cv_compare.py','cv_marker.json','hotel.py','depth_head.py']]
    fixed(D/'environment.json',dict(git=git,packages=runtime['packages'],python=sys.version,gpu=torch.cuda.get_device_name(),
          cuda=torch.version.cuda,protocol=protocol,model=runtime['weights'],encoder=ref['encoder_sha256'],
          tfidf=b.tolist(),source={p.name:digest(p) for p in files}))
    return rows,y,f

def benchmark(dest,cfg,rows,f):
    # Rebuild only the first outer training pool. Time live single-review inference.
    model,tok,_=cv.load_checkpoint(str(cv.BASE))
    model.eval().requires_grad_(False)
    meta=load(dest/'fold1/metrics.json')
    feats=rp.cached_features(cfg,rows,tok,meta['encoder_sha256'])
    ix=np.flatnonzero(f!=0)
    dev=torch.device('cuda')
    pool=rp.ReferencePool(cfg,dev)
    pool.fit([x[ix] for x in feats],cv.subset(rows,ix))
    del feats
    cv.restore(model,dest/'fold1')
    assert cv.checksum(cv.head(model).items())==meta['trained_head_sha256']
    s=rp.ReferenceScorer.__new__(rp.ReferenceScorer)
    s.model,s.tok,s.device,s.config,s.pool,s.bias=model.to(dev),tok,dev,cfg,pool,meta['fit']['intercept']
    ids=np.random.default_rng(42).choice(np.flatnonzero(f==0),33,replace=False)
    test=[dict(review=rows[i]['review']) for i in ids]
    s.predict(test[:1])
    torch.cuda.synchronize()
    start=time.perf_counter()
    values=np.array([s.predict([r])[0] for r in test[1:]])
    torch.cuda.synchronize()
    ms=(time.perf_counter()-start)*1000/32
    oof=read(dest/'oof.csv')
    assert np.isfinite(values).all()
    report(dest/'latency.json',dict(ids=[rows[i]['id'] for i in ids[1:]],prompts=rp.prompts(cfg),ms=ms,
        margins=values.tolist(),label_matches=sum(int(z>0)==int(oof[i]['label']) for z,i in zip(values,ids[1:]))))
    return ms

def main():
    rows,y,f=preflight()
    if '--check' in sys.argv: return
    for p in rp.prompts(base):
        assert (CACHE/p/'config.json').exists()
    fixed(D/'cache.json',{p:digest(CACHE/p/'features.npy') for p in rp.prompts(base)})
    results=[]
    for suffix,w,v in specs:
        name='exp4070_'+suffix
        path=D/(name+'.json')
        cfg=config(w,v)
        fixed(path,cfg)
        if not w: cfg.pop('lex')
        dest=C/name
        rec=dict(experiment_name=name,config_path=path.as_posix(),lex_weight=w,penalty=cfg['penalty'],
                 class_exponent=cfg['class_exponent'],view_weights=json.dumps(v),status='running')
        results.append(rec)
        print(name,flush=True)
        with (D/(name+'.log')).open('a',encoding='utf8',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            try:
                print(time.ctime(),space(),rp.prompts(cfg))
                assert space()>3*1024**3
                if not (dest/'summary.json').exists():
                    if dest.exists():
                        dest.rename(dest.with_name(name+'_partial_'+str(time.time_ns())))
                    torch.cuda.reset_peak_memory_stats()
                    t=time.perf_counter()
                    cv.run(SimpleNamespace(config=path,run=name,refit=False,no_lex=not w))
                    report(dest/'timing.json',dict(seconds=time.perf_counter()-t,peak_bytes=torch.cuda.max_memory_allocated(),
                        free_bytes=space(),manager_sha256=digest(Path(__file__))))
                meta=load(dest/'config.json')
                assert meta['reference_pool']==cfg and meta['encoder_sha256']==load(D/'environment.json')['encoder']
                for k in range(1,6):
                    fold=dest/f'fold{k}'
                    m=load(fold/'metrics.json')
                    assert m['encoder_sha256']==meta['encoder_sha256'] and (fold/'head.safetensors').is_file()
                    assert (m['n_train'],m['calibration']['n_train'],m['calibration']['n_valid'],m['held_out']['n'])==(5280,4224,1056,1320)
                pred,vals=cc.verify(name,rows,y,f)
                if not (dest/'comparison.json').exists(): cc.compare(name)
                if suffix=='marker_no_lex' and not (D/'lex_ablation.json').exists():
                    full,a=cc.verify('exp4070_marker',rows,y,f)
                    report(D/'lex_ablation.json',cc.ablation('exp4070_marker',name,rows,y,f,full,a))
                gc.collect()
                torch.cuda.empty_cache()
                if not (dest/'latency.json').exists(): benchmark(dest,cfg,rows,f)
                lat=load(dest/'latency.json')
                m=load(dest/'summary.json')['pooled']
                c=np.array([float(r['confidence']) for r in read(dest/'oof.csv')])
                rec.update({f'fold{i}_f1':z for i,z in enumerate(vals,1)})
                rec.update(mean_macro_f1=vals.mean(),std_macro_f1=vals.std(ddof=1),pooled_oof_macro_f1=m['macro_f1'],
                    accuracy=m['accuracy'],negative_recall=m['recall_neg_pos'][0],positive_recall=m['recall_neg_pos'][1],
                    ece15=m['ece15'],nll=-np.log(np.maximum(1e-15,np.where(pred==y,c,1-c))).mean(),
                    train_time=load(dest/'timing.json')['seconds'],inference_ms=lat['ms'],status='complete')
                print(rec)
            except Exception:
                rec['status']='failed'
                traceback.print_exc()
                raise
            finally:
                write(D/'summary.csv',results)
        print(rec['mean_macro_f1'],rec['train_time'],rec['inference_ms'],flush=True)
        if '--first' in sys.argv: break

if __name__=='__main__': main()
