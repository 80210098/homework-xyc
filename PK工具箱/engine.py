import time,hashlib,json,sys
from pathlib import Path
import decision as d
import torch,numpy as np
from safetensors.torch import save_file
from importlib.metadata import version
torch.set_num_threads(1)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def sha(p):
    with open(p,'rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def check():
    print('正在核对基础快照 1720e3e 和预置头…')
    if version('laya')!='0.4.12' or sys.version_info[:2]!=(3,13):raise ValueError('需要 Python 3.13 和 laya 0.4.12')
    for p,h in load('weights.json').items():
        if sha(p)!=h:raise ValueError('文件损坏，请从完整备份恢复 '+p)
    print(sys.version.split()[0],torch.__version__,version('laya'),torch.cuda.get_device_name() if dev.type=='cuda' else 'CPU 模式，训练会很慢')
def init():
    torch.manual_seed(42)
    model,tok,_=d.load_checkpoint(str(d.BASE))
    model.encoder.requires_grad_(False)
    if d.checksum(model.encoder.state_dict().items())!=load('results/full/metrics.json')['encoder_sha256']:raise ValueError('编码器摘要不符')
    return model.eval().to(dev),tok
def progress(title,i,n,t):
    left=(time.monotonic()-t)*(n-i)/i
    print(f'{title} {i}/{n}，本阶段约剩 {int(left)//60} 分 {int(left)%60} 秒')
def blocks(rows,fn,title,size=32):
    t=time.monotonic()
    for i in range(0,len(rows),size):
        yield fn(rows[i:i+size])
        if i%(size*4)==0 or i+size>=len(rows):progress(title,min(i+size,len(rows)),len(rows),t)
def score(model,tok,rows,folder=None):
    if folder and (folder/'references.safetensors').exists():
        from reference_pool import ReferenceScorer
        fn=ReferenceScorer(model,tok,dev,load(folder/'metrics.json'),folder).predict
    else:fn=lambda batch:d.score_reviews(model,tok,batch,dev,['original'])
    with torch.no_grad():return np.concatenate(list(blocks(rows,fn,'逐批预测')))
def train(train,valid,out,e02):
    check()
    model,tok=init()
    before=d.checksum(model.encoder.state_dict().items())
    initial=d.checksum(d.head(model).items())
    gold=np.array([int(r['label']) for r in valid])
    info=dict(encoder_sha256=before,snapshot=load('results/full/metrics.json')['snapshot'],n_train=len(train),n_valid=len(valid),initial_head=initial)
    def save():
        save_file({k:v.cpu().contiguous() for k,v in d.head(model).items()},str(out/'head.safetensors'))
    if not e02:
        examples=d.items(tok,train)
        cfg=d.TrainConfig(loss='soft-ce',freeze_encoder=True,epochs=2,micro_batch=2,grad_accum=1,head_lr=.0001,seed=42,amp=False,log_every=0)
        info['history']=[]
        t=time.monotonic()
        step=0
        def count(*args):
            nonlocal step
            if model.training:
                step+=1
                if step%50==0 or step==1:progress('原生头训练',step,2*((len(train)+1)//2),t)
        hook=model.register_forward_hook(count)
        def finish(epoch,loss):
            model.eval()
            m=d.metrics(score(model,tok,valid),gold)
            print(f"第 {epoch+1}/2 轮，验证宏 F1 {m['macro_f1']:.3%}")
            if not info['history'] or m['macro_f1']>max(a['macro_f1'] for a in info['history']):save()
            info['history'].append(dict(loss=loss,**m))
            model.train()
            model.encoder.eval()
        d.train_model(model,tok,examples,cfg,dev,d.LIMIT,d.PREFIX,on_epoch_end=finish)
        hook.remove()
    else:
        import reference_pool as rp,reference_head as rh
        cfg=load('E02.json')
        if len(train)>11280:raise ValueError('E02 超过参考库容量，请改选原生头')
        model.requires_grad_(False)
        parts=list(blocks(train,lambda b:rp.live_features(cfg,b,model,tok,dev),'提取本次训练集表示'))
        pool=rp.ReferencePool(cfg,dev)
        basis=pool.fit([torch.cat(x) for x in zip(*parts)],train)
        print('正在拟合评分层并保存本次训练参考库…')
        fit=rh.fit_scorer(model,basis,torch.tensor([float(r['label']) for r in train],device=dev),cfg['penalty'],cfg['class_exponent'])
        pool.save(out)
        save()
        info.update(reference_pool=cfg,fit=fit,sha256={k:sha(out/k) for k in ['head.safetensors','references.safetensors','vocab.json']})
        d.report(out/'metrics.json',info)
        del parts,pool,basis
    if d.checksum(model.encoder.state_dict().items())!=before:raise RuntimeError('编码器发生变化，停止保存')
    del model
    model,tok=init()
    d.restore(model,out)
    trained=d.checksum(d.head(model).items())
    if initial==trained:raise RuntimeError('决策头没有变化')
    logits=score(model,tok,valid,out)
    temp=d.temperature(logits,gold)
    if not np.isfinite(logits).all() or not 0<temp<1e5:raise RuntimeError('校准异常')
    info.update(temperature=temp,trained_head_sha256=trained,valid=d.metrics(logits,gold,temp))
    d.report(out/'metrics.json',info)
    d.report(out/'verified.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
    print(f"重载成功，验证宏 F1 {info['valid']['macro_f1']:.3%}，温度 {temp:.5f}，冻结检查通过")
def verify(folder):
    check()
    if folder.name not in ('original','full'):
        for p,h in load(folder/'verified.json').items():
            if sha(folder/p)!=h:raise ValueError('训练产物已改变 '+p)
def predict(folder,rows):
    verify(folder)
    model,tok=init()
    if folder.name=='original':
        temp=1.
        logits=score(model,tok,rows)
    else:
        d.restore(model,folder)
        temp=load(folder/'metrics.json')['temperature']
        logits=score(model,tok,rows,folder)
    if not np.isfinite(logits).all():raise ValueError('预测分数异常')
    return d.predicted(rows,logits,temp)
