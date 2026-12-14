"""Cache label-free per-review features for fold-local fitting of Laya's native head."""
import argparse
import hashlib
import json
import os
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from decision import BASE, LIMIT, PREFIX, QUESTIONS, checksum, guest_review, items, load_checkpoint, opening_excerpt, encode_state
from cv_hotel import CACHE, CV_ROOT, dataset
from laya.common import build_head
from laya.train import collate_items, encode_item, to_internal
from hotel import report

DEPTHS = (1, 3, 6, 9, 12, 14, 16, 18, 20, 22)
POOL = ('mean','first','last','max','markers','std','mean_abs','early')


def summarize_layers(out, batch, mask, prefix, flip):
    h = torch.stack([out.hidden_states[d] for d in DEPTHS])
    h = F.layer_norm(h, (h.size(-1),))
    pos = torch.arange(mask.size(1),device=mask.device) - prefix
    length = mask.sum(1,keepdim=True) - 1 - prefix
    keep = (pos >= 0) & (pos < length)
    def avg(values,subset):
        return (values*subset[None,:,:,None]).sum(2) / subset.sum(1).clamp_min(1)[None,:,None]
    mean = avg(h,keep)
    first = avg(h,keep & (pos < length*.4))
    last = avg(h,keep & (pos >= length*.6))
    peak = h.masked_fill(~keep[None,:,:,None],-1e3).amax(2)
    peak = torch.where((length>0)[None,:,:],peak,torch.zeros_like(peak))
    marker = batch['marker_pos'].to(h.device)
    ix = torch.arange(len(marker), device=h.device)
    delta = (h[:,ix,marker[:,1]]-h[:,ix,marker[:,0]]) * (-1 if flip else 1)
    std = (avg(h.square(),keep)-mean.square()).clamp_min(0).sqrt()
    ma = avg(h.abs(),keep)
    early = avg(h,keep & (pos < 15))
    return torch.stack((mean,first,last,peak,delta,std,ma,early),dim=2).transpose(0,1)


def prepare_inputs(tok, rows, prompt, crop=False):
    if crop:
        rows = [{'review':opening_excerpt(guest_review(r['review']))} for r in rows]
    if prompt == 'text':
        encoded = []
        for row in rows:
            content = encode_state(tok,guest_review(row['review']),LIMIT-2)
            encoded.append(dict(ids=[tok.cls_token_id,*content,tok.sep_token_id],
                                markers=[0,len(content)+1],qtype=0))
        return encoded,1
    if QUESTIONS[prompt]['type'] != 'choice' or len(QUESTIONS[prompt]['criteria']) != 2:
        raise ValueError('Expected a binary choice question')
    records = items(tok,rows,False,prompt)
    encoded = [encode_item(tok,r,LIMIT,PREFIX) for r in records]
    prefix = len(build_head(tok,to_internal('sentiment',QUESTIONS[prompt]),PREFIX)[0])
    return encoded,prefix


@torch.no_grad()
def extract(model,tok,rows,prompt,crop,device):
    tag = prompt+('_opening' if crop else '')
    folder = CACHE / tag
    folder.mkdir(parents=True,exist_ok=True)
    encoded,prefix = prepare_inputs(tok,rows,prompt,crop)
    spec = dict(prompt=prompt,opening=crop,depths=list(DEPTHS),pools=list(POOL),prefix=prefix,
                encoder=checksum(model.encoder.state_dict().items()),
                data=json.loads((CV_ROOT/'protocol.json').read_text(encoding='utf-8')),
                ids_sha256=hashlib.sha256(json.dumps([e['ids'] for e in encoded]).encode()).hexdigest())
    dest=folder/'features.npy'
    if dest.exists() and (folder/'config.json').exists():
        if json.loads((folder/'config.json').read_text(encoding='utf-8'))!=spec:
            raise ValueError(f'Invalid cache for {tag}')
        return
    tmp=tempfile.NamedTemporaryFile(dir=folder,suffix='.npy',delete=False)
    tmp.close()
    bank=np.lib.format.open_memmap(tmp.name,mode='w+',dtype=np.float16,shape=(len(rows),len(DEPTHS),len(POOL),768))
    order=sorted(range(len(rows)),key=lambda i:len(encoded[i]['ids']))
    for start in range(0,len(order),2):
        ix=order[start:start+2]
        batch=collate_items([[encoded[i] for i in ix]],tok.pad_token_id)
        mask=batch['attention_mask'].to(device)
        output=model.encoder(input_ids=batch['input_ids'].to(device),attention_mask=mask,output_hidden_states=True)
        bank[ix]=summarize_layers(output,batch,mask,prefix,prompt.endswith('_flip')).half().cpu().numpy()
        if start%1200==0:print(tag,start,len(rows),flush=True)
    bank.flush()
    del bank
    os.replace(tmp.name,dest)
    report(folder/'config.json',spec)
    print(tag,'complete',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prompts',nargs='+',default=['guest','guest_flip'])
    parser.add_argument('--opening',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    model,tok,_=load_checkpoint(str(BASE))
    model.cuda().requires_grad_(False).eval()
    rows,_,_=dataset()
    for prompt in args.prompts:
        extract(model,tok,rows,prompt,args.opening,torch.device('cuda'))
