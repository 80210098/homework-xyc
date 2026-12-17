from round2 import *
from safetensors.torch import load_file
import decision as d
import ctypes
F=Path('results/pk_final')
N=R/'E02_p0.03'
cfg=load(N/'config.json')
exec(Path('round2_fast.py').read_text().split('rp.live_features=')[0])
torch.set_num_threads(1)
rows,y,f=dataset()
dev=torch.device('cuda')
def init():
    model,tok,_=cv.load_checkpoint(str(cv.BASE))
    model.requires_grad_(False).eval().to(dev)
    return model,tok
def scorer(model,tok,feats,k):
    meta=load(N/f'f{k}.json')
    assert cv.checksum(model.encoder.state_dict().items())==meta['encoder']
    path=N/f'f{k}.safetensors'
    assert digest(path)==meta['sha']
    model.load_state_dict(load_file(str(path)),strict=False)
    ix=np.flatnonzero(f!=k)
    pool=rp.ReferencePool(cfg,dev)
    pool.fit([x[ix] for x in feats],cv.subset(rows,ix))
    s=rp.ReferenceScorer.__new__(rp.ReferenceScorer)
    s.model,s.tok,s.device,s.config,s.pool,s.bias=model,tok,dev,cfg,pool,meta['outer']['intercept']
    return s,meta['cal']['temperature'][0]
def power():
    buf=(ctypes.c_ubyte*12)()
    assert ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(buf))
    return list(buf[:3])
@torch.no_grad()
def main():
    model,tok=init()
    feats=rp.cached_features(cfg,rows,tok,cv.checksum(model.encoder.state_dict().items()))
    s,t=scorer(model,tok,feats,0)
    del feats
    pure,_=init()
    cv.restore(pure,Path('results/full'))
    temp=load(Path('results/full/metrics.json'))['temperature']
    ids=np.random.default_rng(42).choice(np.flatnonzero(f==0),201,replace=False)
    old=read(N/'oof.csv')
    original=rp.live_features
    bench=[]
    for j in range(3):
        for mode in np.roll(['standard','joint','native'],j):
            rp.live_features=joint if mode=='joint' else original
            def run(i):
                r=[dict(review=rows[i]['review'])]
                z=d.score_reviews(pure,tok,r,dev,['original'])[0]/temp if mode=='native' else s.predict(r)[0]*t
                return z
            run(ids[0])
            torch.cuda.synchronize()
            start=time.perf_counter()
            z=np.array([run(i) for i in ids[1:]])
            torch.cuda.synchronize()
            ms=5*(time.perf_counter()-start)
            n=int(sum((z>0)==np.array([float(old[i]['temperature'])>0 for i in ids[1:]]))) if mode!='native' else None
            item=dict(mode=str(mode),rep=j+1,ms=ms,match=n,power=power())
            print(item,flush=True)
            bench.append(item)
            write(F/'speed.csv',bench)
            write(F/f'{mode}{j}.csv',[dict(id=rows[i]['id'],logit=v) for i,v in zip(ids[1:],z)])
if __name__=='__main__':
    proc=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,temperature.gpu,pstate,power.draw,clocks.sm,utilization.gpu,memory.used','--format=csv','-l','2'],stdout=open(F/'gpu.csv','w'),creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],stdout=open(F/'processes.csv','w'))
        main()
    finally: proc.terminate()
