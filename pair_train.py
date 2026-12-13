"""Compare opposite-label pairing for the frozen Laya hotel sentiment task."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from laya.common import build_head
from laya.train import to_internal
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from cached_train import CachedEncoder, Features, evaluate_views
from decision import (BASE, DATA, OUT, checksum, guest_review, head, items, load_checkpoint,
                      metrics, opening_excerpt, predicted, read, report, restore, score_reviews,
                      temperature, write)
from decision import QUESTIONS, PREFIX, LIMIT
from hotel import baseline_model

PROMPTS = ['guest', 'guest_flip']


def token_evidence(tok, rows, labels):
    """Map out-of-fold character n-gram contributions to the original review tokens."""
    texts = np.asarray([guest_review(r['review']).replace(tok.mask_token, ' ') for r in rows])
    evidence = np.zeros((len(rows), LIMIT, 2),dtype=np.float32)
    for fit, held in StratifiedKFold(5,shuffle=True,random_state=42).split(texts,labels):
        teacher = baseline_model().fit(texts[fit],labels[fit])
        vectorizer, clf = teacher.steps[0][1], teacher.steps[1][1]
        lexical = dict(zip(vectorizer.get_feature_names_out(), clf.coef_[0]*vectorizer.idf_,strict=True))
        for index in held:
            review = texts[index]
            chars = np.zeros((len(review),2),dtype=np.float32)
            for start in range(len(review)):
                for size in range(1,min(3,len(review)-start)+1):
                    value = lexical.get(review[start:start+size].lower(),0.)
                    chars[start:start+size,int(value>0)] += abs(value)/size
            offsets = tok(review,add_special_tokens=False,truncation=True,max_length=LIMIT,
                          return_offsets_mapping=True)['offset_mapping']
            for pos,(a,b) in enumerate(offsets):
                if b>a: evidence[index,pos]=chars[a:b].mean(0)
    return torch.from_numpy(evidence)


def alignment_loss(attn, states, view, indices, prefix, lexical, reverse):
    """KL on the review part of the last native attention layer, using its actual Q and K."""
    b,length,width=states.shape
    idx=torch.as_tensor(indices,device=states.device)
    markers=view.markers[idx]
    qin=states.gather(1,markers[:,:,None].expand(-1,-1,width))
    qw,kw,_=attn.in_proj_weight.chunk(3)
    qb,kb,_=attn.in_proj_bias.chunk(3)
    nh=attn.num_heads; dim=width//nh
    q=F.linear(qin,qw,qb).reshape(b,2,nh,dim).transpose(1,2)
    k=F.linear(states,kw,kb).reshape(b,length,nh,dim).transpose(1,2)
    scores=(q@k.transpose(-2,-1))/math.sqrt(dim)
    positions=torch.arange(length,device=states.device)
    mask=(positions>=prefix)&(positions<view.lengths[idx,None]-1)
    # Empty reviews have no evidence; keep the softmax finite and give these rows zero weight.
    safe_mask=mask.clone(); safe_mask[:,0] |= ~mask.any(1)
    logprob=F.log_softmax(scores.masked_fill(~safe_mask[:,None,None,:],-1e4),dim=-1)
    logprob=torch.logsumexp(logprob,dim=1)-math.log(nh)
    target=lexical[idx[:,None],(positions-prefix).clamp(0,LIMIT-1)[None,:]].transpose(1,2)
    if reverse: target=target.flip([1])
    target=target*mask[:,None,:]; total=target.sum(-1,keepdim=True)
    target=target/total.clamp_min(1e-8)
    return (target*(target.clamp_min(1e-8).log()-logprob)).sum(-1).mean()


def pair_schedule(y, similarity, rng):
    pos = rng.permutation(np.flatnonzero(y == 1))
    neg = np.flatnonzero(y == 0)
    quota = np.full(len(neg), len(pos)//len(neg))
    quota[rng.permutation(len(neg))[:len(pos)%len(neg)]] += 1
    if similarity is None:
        return list(zip(pos, rng.permutation(np.repeat(neg,quota)), strict=True))
    pairs = []
    for anchor in pos:
        eligible = np.flatnonzero(quota)
        affinities = similarity[anchor, eligible]
        k = min(4,len(eligible))
        pool = np.argpartition(affinities,-k)[-k:]
        slot = eligible[rng.choice(pool)] if (affinities[pool] > 0).any() else rng.choice(eligible)
        pairs.append((anchor,neg[slot]))
        quota[slot] -= 1
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--pairs',choices=['random','similar'],required=True)
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--seed',type=int,default=47)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--rank-weight',type=float,default=.2)
    parser.add_argument('--evidence-weight',type=float,default=0.)
    parser.add_argument('--macro-weight',type=float,default=0.,
                        help='Add a soft macro-F1 gradient estimated from running class probabilities')
    parser.add_argument('--train-opening',action='store_true',
                        help='Train on the same two option orders and 60/40 full/opening margin used at deployment')
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or min(args.rank_weight,args.evidence_weight,args.macro_weight)<0: parser.error('invalid training budget')
    if args.train_opening and args.evidence_weight: parser.error('evidence supervision expects a single full-text view per training step')
    tr = read(DATA/'train.csv')
    va = read(DATA/'valid.csv')
    y = np.asarray([int(r['label']) for r in tr])
    gold = np.asarray([int(r['label']) for r in va])
    train_digest = hashlib.sha256((DATA/'train.csv').read_bytes()).hexdigest()
    oof = json.loads((BASE.parent/'train_agreement.json').read_text(encoding='utf-8'))
    assert oof['train_sha256'] == train_digest
    weights = .25 + np.asarray(oof['confidence'])**2
    counts = np.bincount(y)
    for c in (0,1):
        weights[y==c] /= weights[y==c].mean()
        weights[y==c] *= 2*np.sqrt(counts[c])/np.sqrt(counts).sum()
    sim = None
    if args.pairs == 'similar':
        x = TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,sublinear_tf=True,
                            dtype=np.float32).fit_transform([guest_review(r['review']) for r in tr])
        sim = (x @ x[y==0].T).toarray()
        sim[sim >= .85] = 0  # avoid nearly identical passages with conflicting labels
    dest = OUT/args.run
    dest.mkdir(parents=True,exist_ok=False)
    dev = torch.device('cuda')
    torch.set_num_threads(1)
    model,tok,_ = load_checkpoint(str(BASE))
    model.to(dev).eval()
    restore(model,OUT/'gpu_weighted')
    model.encoder.requires_grad_(False)
    enc_hash = checksum(model.encoder.state_dict().items())
    baseline_meta=json.loads((OUT/'gpu_opening/metrics.json').read_text())
    assert enc_hash == baseline_meta['encoder_sha256']
    report(dest/'config.json',dict(**vars(args),init_run='gpu_weighted',prompts=PROMPTS,freeze_encoder=True,
           train_sha256=train_digest, valid_sha256=hashlib.sha256((DATA/'valid.csv').read_bytes()).hexdigest(),
           micro_batch=2,accum=4,excerpt_kind='opening',excerpt_weight=.4,selection='valid_macro_f1'))
    rows=tr+va
    views=[Features(model,tok,items(tok,rows,prompt=p),enc_hash,dev,host_cache=True) for p in PROMPTS]
    positions,excerpts=[],[]
    selected_rows=rows if args.train_opening else va
    for i,r in enumerate(selected_rows):
        text=guest_review(r['review']);part=opening_excerpt(text)
        if part!=text:
            positions.append(i);excerpts.append({'review':part})
    local=[Features(model,tok,items(tok,excerpts,False,p),enc_hash,dev,
                    host_cache=args.train_opening) for p in PROMPTS]
    excerpt_lookup=dict(zip(positions,range(len(positions)),strict=True))
    if args.train_opening:
        valid_positions=[i-len(tr) for i in positions if i>=len(tr)]
        valid_excerpts=[excerpt_lookup[i+len(tr)] for i in valid_positions]
    else:
        valid_positions=positions;valid_excerpts=list(range(len(positions)))
    ids=list(range(len(tr),len(tr)+len(va)))
    def valid_scores(current):
        scores=evaluate_views(current,views,PROMPTS,ids).astype('d')
        scores[valid_positions]+=.4*(evaluate_views(current,local,PROMPTS,valid_excerpts)-scores[valid_positions])
        return scores
    encoder=model.encoder
    model.encoder=CachedEncoder()
    initial=metrics(valid_scores(model),gold)['macro_f1']
    assert abs(initial-baseline_meta['valid']['macro_f1'])<1e-9
    torch.manual_seed(args.seed)
    w=torch.as_tensor(weights,device=dev,dtype=torch.float32)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    accum=4
    updates=math.ceil(counts[1]/accum)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=updates*args.epochs,eta_min=1e-6)
    ema=AveragedModel(model,multi_avg_fn=get_ema_multi_avg_fn(.995))
    captures=[]
    if args.evidence_weight:
        print('Mapping training-fold lexical evidence',flush=True)
        lexical=token_evidence(tok,tr,y).to(dev)
        prefixes=[len(build_head(tok,to_internal('sentiment',QUESTIONS[p]),PREFIX)[0]) for p in PROMPTS]
        attn=model.head.layers[-1].self_attn
        hook=attn.register_forward_pre_hook(lambda module,inputs: captures.append(inputs[0]) if module.training else None)
    history=[];best=-1
    class_means=torch.full((2,),.5,device=dev)
    prior=counts[1]/len(tr)
    for epoch in range(1,args.epochs+1):
        pairs=pair_schedule(y,sim,np.random.default_rng(args.seed+epoch-1))
        seen=np.bincount(np.asarray(pairs).ravel(),minlength=len(tr));assert (seen>0).all()
        model.train()
        epoch_sum=torch.zeros(3,device=dev)
        for idx,(pos,neg) in enumerate(pairs):
            vi=(idx+epoch-1)%2
            logits,labels=views[vi].forward(model,[pos,neg])
            margin=logits[:,1]-logits[:,0]
            if vi:margin=-margin
            importance=w[[pos,neg]]
            ce=(F.cross_entropy(logits,labels,label_smoothing=.04,reduction='none')*importance).mean()
            if args.train_opening:
                alt,_=views[1-vi].forward(model,[pos,neg])
                margin=.5*(margin+(1 if vi else -1)*(alt[:,1]-alt[:,0]))
                local_slots=[i for i,src in enumerate((pos,neg)) if src in excerpt_lookup]
                if local_slots:
                    local_ids=[excerpt_lookup[(pos,neg)[i]] for i in local_slots]
                    out0,_=local[0].forward(model,local_ids)
                    out1,_=local[1].forward(model,local_ids)
                    local_margin=.5*(out0[:,1]-out0[:,0]-out1[:,1]+out1[:,0])
                    original=margin
                    margin=margin.clone()
                    margin[local_slots]=original[local_slots]+.4*(local_margin-original[local_slots])
                target=margin.new_tensor([.98,.02])
                ce=(F.binary_cross_entropy_with_logits(margin,target,reduction='none')*importance).mean()
            rank=F.softplus(1.-margin[0]+margin[1])*importance.prod().sqrt()
            divisor=min(accum,len(pairs)-(idx//accum)*accum)
            loss=ce+args.rank_weight*rank
            if args.macro_weight:
                probability=margin.sigmoid()  # positive anchor, negative partner
                with torch.no_grad():
                    class_means.lerp_(probability.detach(),.01)
                    u,v=class_means.unbind()
                    tp=prior*u; tn=(1-prior)*(1-v)
                    den_p=prior+tp+(1-prior)*v
                    den_n=1-prior+tn+prior*(1-u)
                    # Derivatives of half the sum of the two soft class F1 values.
                    benefit_p=prior*((den_p-tp)/den_p.square()+tn/den_n.square())
                    cost_n=(1-prior)*(tp/den_p.square()+(den_n-tn)/den_n.square())
                loss=loss+args.macro_weight*(benefit_p*(1-probability[0])+cost_n*probability[1])
            if args.evidence_weight:
                loss=loss+args.evidence_weight*alignment_loss(
                    attn,captures.pop(),views[vi],[pos,neg],prefixes[vi],lexical,vi==1)
            (loss/divisor).backward()
            epoch_sum+=torch.stack((ce.detach(),rank.detach(),loss.detach()))
            if (idx+1)%accum==0 or idx+1==len(pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step();ema.update_parameters(model);sched.step();opt.zero_grad(set_to_none=True)
            if (idx+1)%1000==0:print('epoch',epoch,'pairs',idx+1,'/',len(pairs),flush=True)
        scores=valid_scores(ema.module);m=metrics(scores,gold)
        entry=dict(epoch=epoch,ce=float(epoch_sum[0]/len(pairs)),rank_loss=float(epoch_sum[1]/len(pairs)),
                   training_loss=float(epoch_sum[2]/len(pairs)),
                   valid_macro_f1=m['macro_f1'],recall_neg_pos=m['recall_neg_pos'])
        if sim is not None:
            anchors,partners=np.asarray(pairs).T
            entry['mean_pair_similarity']=float(np.mean(sim[anchors,np.searchsorted(np.flatnonzero(y==0),partners)]))
        history.append(entry);report(dest/'history.json',history);print(entry,flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1'];save_file({k:v.cpu().contiguous() for k,v in head(ema.module).items()},str(dest/'head.safetensors'))
    if args.evidence_weight: hook.remove()
    restore(model,dest);cached=valid_scores(model)
    assert checksum(encoder.state_dict().items()) == enc_hash
    del local,views,opt,sched,ema,model,encoder
    deployed,tok,_=load_checkpoint(str(BASE));restore(deployed,dest)
    scores=score_reviews(deployed.to(dev),tok,va,dev,PROMPTS,.4,'opening')
    np.testing.assert_allclose(scores,cached,atol=.005,rtol=.001)
    t=temperature(scores,gold)
    report(dest/'metrics.json',dict(valid=metrics(scores,gold,t),temperature=t,prompts=PROMPTS,features='last',
           excerpt_kind='opening',excerpt_weight=.4,encoder_sha256=enc_hash,initial_valid_f1=initial,
           reload_max_abs_delta=float(abs(scores-cached).max()),best_epoch=max(history,key=lambda e:e['valid_macro_f1'])['epoch']))
    write(dest/'valid_predictions.csv',predicted(va,scores,t))
    print('Reloaded validation:',metrics(scores,gold,t),flush=True)


if __name__=='__main__':
    main()
