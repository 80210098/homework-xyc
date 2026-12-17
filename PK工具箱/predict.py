import argparse,csv,json,time,math
from pathlib import Path
cwd=Path.cwd()
import offline_guard
import engine as e

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--topic',type=int,choices=[1],required=True)
    p.add_argument('--input',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--batch_size',type=int,choices=[1],default=1)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a=p.parse_args()
    out=cwd/a.output
    meta=Path(str(out)+'.meta.json')
    if out.exists() or meta.exists():raise FileExistsError(out)
    with (cwd/a.input).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f,strict=True))
    if not rows or len({r['id'] for r in rows})!=len(rows) or any(not r['id'].strip() or not r['review'].strip() for r in rows):raise ValueError('输入异常')
    e.dev=e.torch.device(a.device)
    e.check()
    def sync():
        if a.device=='cuda':e.torch.cuda.synchronize()
    start=time.perf_counter()
    model,tok=e.init()
    model.requires_grad_(False)
    sync()
    load=time.perf_counter()-start
    result=[]
    with e.torch.no_grad():
        for i,row in enumerate(rows,1):
            t=time.perf_counter()
            scores=e.d.score_reviews(model,tok,[row],e.dev,['original'])
            pred=e.d.predicted([row],scores,1.0)[0]
            sync()
            ms=(time.perf_counter()-t)*1000
            if not math.isfinite(scores[0]) or not .5<=pred['confidence']<=1:raise ValueError(row['id'])
            result.append([row['id'],pred['label'],pred['confidence'],ms])
            if i%20==0:print(i,len(rows))
    total=sum(r[-1] for r in result)
    stats=dict(topic=1,num_samples=len(rows),batch_size=1,device=a.device,model_load_sec=load,inference_sec=total/1000,avg_inference_ms=total/len(rows))
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','pred_label','confidence','latency_ms'])
        w.writerows(result)
    with meta.open('x',encoding='utf8') as f:json.dump(stats,f,indent=2,allow_nan=False)
    print(stats)
if __name__=='__main__':main()
