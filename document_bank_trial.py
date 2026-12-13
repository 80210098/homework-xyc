"""Explore a single encoder pass with native Laya head attention over multi-depth review summaries."""
import argparse
import copy
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from safetensors.torch import save_file
from laya.train import collate_items, encode_item

from cached_train import CachedEncoder
from decision import (BASE, DATA, LIMIT, PREFIX, OUT, checksum, head, items, load_checkpoint,
                      metrics, predicted, read, report, restore, temperature, write)

DEPTHS = (4, 9, 14, 19, 22)


def native_head(model):
    compact = copy.copy(model)
    compact._modules = dict(model._modules,encoder=CachedEncoder())
    return compact


@torch.no_grad()
def summary_batch(encoder, tok, batch, device):
    b = collate_items([batch],tok.pad_token_id)
    ids, mask = b['input_ids'].to(device), b['attention_mask'].to(device)
    positions = b['marker_pos'].to(device)
    out = encoder(input_ids=ids,attention_mask=mask,output_hidden_states=True)
    gather = positions[:,:,None].expand(-1,-1,out.last_hidden_state.shape[-1])
    markers = out.last_hidden_state.gather(1,gather)
    review = ((ids == tok.sep_token_id).cumsum(1) >= 2) & mask.bool() & (ids != tok.sep_token_id)
    count = review.sum(1,keepdim=True); order = review.cumsum(1)
    third = (count+2)//3
    prefix = review & (order <= third); ending = review & (order > count-third)
    def mean(states, selected):
        return (states*selected.unsqueeze(-1)).sum(1)/selected.sum(1,keepdim=True).clamp_min(1)
    segments = []
    for depth in DEPTHS:
        layer = out.last_hidden_state if depth == 22 else encoder.final_norm(out.hidden_states[depth])
        segments.extend((mean(layer,review),mean(layer,prefix),mean(layer,ending)))
        # Max pooling exposes sparse evidence that disappears in a document average.
        peak = layer.masked_fill(~review[:,:,None],-1e4).amax(1)
        segments.append(torch.where(count>0,F.layer_norm(peak,(peak.shape[-1],)),torch.zeros_like(peak)))
    return torch.cat((markers,torch.stack(segments,dim=1)),dim=1)


@torch.no_grad()
def collect(encoder, tok, rows, device, labelled=False):
    examples = [encode_item(tok,it,LIMIT,PREFIX) for it in items(tok,rows,labelled,prompt='guest')]
    order = sorted(range(len(rows)),key=lambda i:len(examples[i]['ids']))
    out = torch.empty(len(rows),2+4*len(DEPTHS),encoder.config.hidden_size)
    for start in range(0,len(rows),2):
        ix=order[start:start+2]
        out[ix] = summary_batch(encoder,tok,[examples[i] for i in ix],device).cpu()
        if start%1500==0 and len(rows)>2000:print('Frozen summaries',start,len(rows),flush=True)
    return out


def margins(model,x):
    b,t,_=x.shape; dev=x.device
    logits,_ = model(x,torch.ones(b,t,dtype=torch.bool,device=dev),
                     torch.arange(2,device=dev).expand(b,2),torch.ones(b,2,dtype=torch.bool,device=dev),
                     torch.zeros(b,dtype=torch.long,device=dev))
    return logits[:,1]-logits[:,0]


@torch.no_grad()
def evaluate(model,x):
    model.eval()
    return torch.cat([margins(model,batch) for batch in x.split(2)]).cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--epochs',type=int,default=8);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args(); dest=OUT/args.run;dest.mkdir(exist_ok=False)
    dev=torch.device('cuda');torch.set_num_threads(1)
    model,tok,_=load_checkpoint(str(BASE)); model.to(dev).eval();model.encoder.requires_grad_(False)
    digest=checksum(model.encoder.state_dict().items()); restore(model,OUT/'gpu_weighted')
    tr,va=read(DATA/'train.csv'),read(DATA/'valid.csv'); gold=np.array([int(r['label']) for r in va])
    split_hashes={s:hashlib.sha256((DATA/f'{s}.csv').read_bytes()).hexdigest() for s in ('train','valid')}
    key=hashlib.sha256((str(DEPTHS)+digest+str(split_hashes)+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()[:20]
    cache=BASE.parent/f'document_bank_{key}.npy'
    if cache.exists():x=torch.from_numpy(np.load(cache))
    else:
        x=collect(model.encoder,tok,tr+va,dev)
        partial=cache.with_suffix('.part')
        with partial.open('wb') as f:np.save(f,x.numpy())
        partial.replace(cache)
    train,valid=x.to(dev).split([len(tr),len(va)]); y=torch.tensor([int(r['label']) for r in tr],device=dev)
    current=native_head(model);initial_head=checksum(head(current).items())
    opt=torch.optim.AdamW(current.parameters(),lr=5e-5,fused=True,weight_decay=.01)
    acc=8;steps=math.ceil(len(tr)/2)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=math.ceil(steps/acc)*args.epochs,eta_min=1e-6)
    ema=AveragedModel(current,multi_avg_fn=get_ema_multi_avg_fn(.99));weights=torch.tensor([1.2837,.86976],device=dev)
    history=[];best=-1.;torch.manual_seed(args.seed)
    report(dest/'config.json',dict(**vars(args),depths=list(DEPTHS),frozen_encoder=digest,data_sha256=split_hashes,
           representation='native option slots plus whole, first-third, last-third and maximum pooling by depth',
           init_run='gpu_weighted',micro_batch=2,grad_accum=acc,lr=5e-5,ema=.99,max_tokens=LIMIT))
    for e in range(args.epochs):
        order=list(range(len(tr)));random.Random(args.seed+e).shuffle(order); current.train()
        total=torch.zeros((),device=dev)
        for i in range(steps):
            idx=order[2*i:2*i+2]; scores=margins(current,train[idx])
            loss=(weights[y[idx]]*F.binary_cross_entropy_with_logits(scores,.02+.96*y[idx].float(),reduction='none')).mean()
            (loss/min(acc,steps-(i//acc)*acc)).backward();total+=loss.detach()
            if (i+1)%acc==0 or i==steps-1:
                torch.nn.utils.clip_grad_norm_(current.parameters(),1.);opt.step();ema.update_parameters(current)
                sched.step();opt.zero_grad(set_to_none=True)
        v=evaluate(ema.module,valid);val=metrics(v,gold)['macro_f1']
        entry=dict(epoch=e+1,loss=total.item()/steps,valid_macro_f1=val);history.append(entry)
        report(dest/'history.json',history);print(entry,flush=True)
        if val>best:
            best=val; save_file({k:t.detach().cpu().contiguous() for k,t in head(ema.module).items()},str(dest/'head.safetensors'))
    restore(current,dest); cached=evaluate(current,valid)
    assert checksum(model.encoder.state_dict().items())==digest and checksum(head(current).items())!=initial_head
    del model,current,ema,opt,sched,train,valid
    reloaded,tok,_=load_checkpoint(str(BASE));restore(reloaded,dest);reloaded.to(dev).eval()
    v=evaluate(native_head(reloaded),collect(reloaded.encoder,tok,va,dev).to(dev))
    np.testing.assert_allclose(cached,v,rtol=1e-3,atol=.003)
    temp=temperature(v,gold)
    # The representation is explicitly recorded so it cannot be mistaken for standard decision.py input.
    report(dest/'document_validation.json',dict(temperature=temp,valid=metrics(v,gold,temp),encoder_sha256=digest,
           head_changed=True,representation='document_bank',reload_max_abs_delta=float(np.max(abs(cached-v)))))
    write(dest/'valid_predictions.csv',predicted(va,v,temp)); print('Reloaded',metrics(v,gold,temp),flush=True)

if __name__=='__main__':main()
