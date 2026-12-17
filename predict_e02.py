"""Offline, single-review E02 inference with five saved scoring heads."""
from pathlib import Path
import argparse, copy, csv, json, math, sys, time, zipfile
root = Path(__file__).resolve().parent
cwd = Path.cwd()
sys.path.append(str(root/'PK工具箱'))
import offline_guard
import numpy as np
from scipy.special import expit
from safetensors.torch import load_file
import torch
import decision as d
from cv_hotel import dataset
from depth_head import shared_head
import reference_pool as rp
from hotel import read

run = root/'results/exp4070_round2/E02_p0.03'
def load(p):
    return json.loads(p.read_text(encoding='utf8'))

def joint(cfg,row,model,tok,device):
    # Same two question orders in one encoder call as round2_fast.py.
    a,p=rp.prepare_inputs(tok,[row],'guest')
    b,q=rp.prepare_inputs(tok,[row],'guest_flip')
    assert p==q and len(a)==len(b)==1
    batch=rp.collate_items([a+b],tok.pad_token_id)
    mask=batch['attention_mask'].to(device)
    output=model.encoder(input_ids=batch['input_ids'].to(device),attention_mask=mask,output_hidden_states=True)
    x=rp.summarize_layers(output,batch,mask,p,False).half()
    x[1,:,rp.POOL.index('markers')].neg_()
    arr=x.cpu().numpy()
    return rp.assemble(cfg,{'guest':arr[:1],'guest_flip':arr[1:]})

def score(fold,features,rows):
    head,pool,bias,scale=fold
    z=rp.forward_slots(head,pool.transform(features,rows))+bias
    return z.double()*scale

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--topic',type=int,choices=[1],required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch_size',type=int,choices=[1],default=1)
    p.add_argument('--device',choices=['cuda'],default='cuda')
    args=p.parse_args()
    src=cwd/args.input
    out=cwd/args.output
    meta=Path(str(out)+'.meta.json')
    archive=out.parent.with_name(out.parent.name+'.zip')
    assert not any(x.exists() for x in (out,meta,archive))
    input_hash=rp.digest(src)
    test=read(src)
    assert len(test)==len({r['id'] for r in test}) and test
    assert all(r['review'].strip() and r['id'].strip() for r in test)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device=torch.device(args.device)
    cfg=load(run/'config.json')
    assert cfg==load(root/'PK工具箱/E02.json')
    assert rp.prompts(cfg)==['guest','guest_flip']
    print('核验本地基础模型、固定折号和特征缓存',flush=True)
    start=time.perf_counter()
    for name,h in load(root/'PK工具箱/weights.json').items():
        if name.startswith('vendor/'):assert rp.digest(root/name)==h,name
    model,tok,_=d.load_checkpoint(str(d.BASE))
    model.requires_grad_(False).eval().to(device)
    encoder=d.checksum(model.encoder.state_dict().items())
    dev,_,assignment=dataset()
    feats=rp.cached_features(cfg,dev,tok,encoder)
    folds=[]
    checks=[]
    for k in range(5):
        m=load(run/f'f{k}.json')
        path=run/f'f{k}.safetensors'
        assert m['encoder']==encoder and m['fold']==k+1 and rp.digest(path)==m['sha']
        h=shared_head(model)
        h.scorer=copy.deepcopy(model.scorer)
        weights=load_file(str(path))
        assert set(weights)=={'scorer.1.weight','scorer.1.bias','scorer.3.weight'}
        assert not h.load_state_dict(weights,strict=False).unexpected_keys
        tr=np.flatnonzero(assignment!=k)
        assert len(tr)==5280
        pool=rp.ReferencePool(cfg,device)
        pool.fit([x[tr] for x in feats],[dev[i] for i in tr])
        scale,shift=m['cal']['temperature']
        assert scale>0 and shift==0
        folds.append((h,pool,m['outer']['intercept'],scale))
        ix=np.flatnonzero(assignment==k)[:8]
        checks.append(([x[ix] for x in feats],[dev[i] for i in ix],np.array(m['raw'][:8])*scale))
        print('已重建第',k+1,'折参考库，权重摘要通过',flush=True)
    del feats
    torch.cuda.synchronize()
    load_sec=time.perf_counter()-start
    result=[]
    for i,row in enumerate(test,1):
        t=time.perf_counter()
        features=joint(cfg,row,model,tok,device)
        logits=torch.cat([score(f,features,[row]) for f in folds]).cpu().numpy()
        assert len(logits)==5 and np.isfinite(logits).all()
        positive=float(expit(logits).mean())
        label=int(positive>.5)
        confidence=positive if label else 1-positive
        torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000
        result.append((row['id'],label,confidence,ms))
        if i%20==0: print('已预测',i,'/',len(test),flush=True)
    total=math.fsum(r[3] for r in result)
    stats=dict(topic=1,num_samples=len(test),batch_size=1,device=args.device,
               model_load_sec=load_sec,inference_sec=total/1000,avg_inference_ms=total/len(test))
    print(stats,flush=True)
    assert rp.digest(src)==input_hash and d.checksum(model.encoder.state_dict().items())==encoder
    for j,(f,(x,r,z)) in enumerate(zip(folds,checks)):
        actual=score(f,x,r).cpu().numpy()
        diff=np.max(np.abs(actual-z))
        print('折外复核',j+1,'最大绝对误差',diff)
        np.testing.assert_allclose(actual,z,atol=.001,rtol=.0001)
    out.parent.mkdir(parents=True,exist_ok=True)
    keys=['id','pred_label','confidence','latency_ms']
    with out.open('x',encoding='utf8',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(keys)
        w.writerows(result)
    with meta.open('x',encoding='utf8') as stream:
        json.dump(stats,stream,allow_nan=False,indent=2)
    rows=read(out)
    assert list(rows[0])==keys and [x['id'] for x in rows]==[x['id'] for x in test]
    assert all(x['pred_label'] in ('0','1') and .5<=float(x['confidence'])<=1 and 0<float(x['latency_ms'])<math.inf for x in rows)
    assert load(meta)==stats
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as pack:
        for file in (out,meta):pack.write(file,file.name)
    with zipfile.ZipFile(archive) as pack:
        assert pack.testzip() is None and pack.namelist()==[out.name,meta.name]
        for file in (out,meta):assert pack.read(file.name)==file.read_bytes()
    print('验收通过',archive,rp.digest(archive))

if __name__=='__main__': main()
