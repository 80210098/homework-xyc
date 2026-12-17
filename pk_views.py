from pk_speed import *
import re
from hotel import predicted
from cv_features import prepare_inputs,summarize_layers
from laya.train import collate_items

turn=re.compile(r'但是|但(?!凡)|然而|不过|可是|却|只是|反而|美中不足|可惜|遗憾')
last=re.compile(r'总体|总的来|整体|总之|总评|综上|总而言之|总的说|下次|再住|再来|推荐|值得|满意|失望')
prompts={'intent':'住客愿意再次入住或向他人推荐这家酒店吗？注意否定语气，未明确时根据全文判断总体满意度。',
         'overall':'综合住客对这次入住的最终评价，考虑转折后的态度和优缺点，整体更接近好评还是差评？'}
def view(t,name):
    t=d.guest_review(t)
    if name=='turn':
        matches=list(turn.finditer(t))
        if matches:
            seg=re.split('[。！？!?；;]',t[matches[-1].end():])[0].strip(' ，,')
            if len(seg)>=4 and seg!=t:return seg
    if name=='final':
        for seg in reversed(re.split('[。！？!?；;，,]',t)):
            if last.search(seg) and len(seg.strip())>=4 and seg.strip()!=t:return seg.strip()
    if name in prompts:return t
    return None

def features(batch,name,model,tok):
    source={}
    for p in ['guest','guest_flip']:
        key=p
        if name in prompts:
            key=name+('_flip' if p.endswith('_flip') else '')
            d.QUESTIONS[key]=dict(d.QUESTIONS[p],instructions=prompts[name])
        encoded,prefix=prepare_inputs(tok,batch,key)
        order=sorted(range(len(batch)),key=lambda i:len(encoded[i]['ids']))
        arrays=[]
        for j in range(0,len(order),12):
            b=collate_items([[encoded[i] for i in order[j:j+12]]],tok.pad_token_id)
            mask=b['attention_mask'].cuda()
            output=model.encoder(input_ids=b['input_ids'].cuda(),attention_mask=mask,output_hidden_states=True)
            arrays.append(summarize_layers(output,b,mask,prefix,p.endswith('flip')).half().cpu().numpy())
        source[p]=np.concatenate(arrays)[np.argsort(order)]
    return rp.assemble(cfg,source)

@torch.no_grad()
def trial():
    model,tok=init()
    enc=cv.checksum(model.encoder.state_dict().items())
    feats=rp.cached_features(cfg,rows,tok,enc)
    old=read(N/'oof.csv')
    g=read(D/'membership.csv')
    assert [r['id'] for r in rows]==[r['id'] for r in g]==[r['id'] for r in old]
    baseline=np.array([float(r['temperature']) for r in old])
    values={'E02':baseline}
    for name in ['turn','final',*prompts]:
        for k in range(5):
            p=F/f'{name}{k}.npz'
            if p.exists():continue
            s,t=scorer(model,tok,feats,k)
            ix=np.flatnonzero(f==k)
            pairs=[(i,view(rows[i]['review'],name)) for i in ix]
            pairs=[(i,x) for i,x in pairs if x]
            ids=[i for i,x in pairs]
            batch=[dict(review=x) for _,x in pairs]
            x=features(batch,name,model,tok)
            v=s.pool.transform(x,batch)
            z=(rh.forward_slots(model,v)+s.bias).cpu().double().numpy()*t
            assert np.isfinite(z).all()
            np.savez(p,ids=ids,z=z)
            print(name,k,len(ids),flush=True)
            del s,v,x
        a=baseline.copy()
        for k in range(5):
            data=np.load(F/f'{name}{k}.npz')
            ix=data['ids']
            assert (f[ix]==k).all()
            a[ix]=.6*baseline[ix]+.4*data['z']
        values[name]=a
    assert enc==cv.checksum(model.encoder.state_dict().items())
    stats=[]
    for name,z in values.items():
        folds=[metrics(z[f==k],y[f==k])['macro_f1'] for k in range(5)]
        m=metrics(z,y)
        rec=dict(name=name,mean=np.mean(folds),pooled=m['macro_f1'],ece=m['ece15'],accuracy=m['accuracy'],negative=m['recall_neg_pos'][0],**{f'fold{k+1}':a for k,a in enumerate(folds)})
        for key in ['先扬后抑','否定推荐或再次入住意愿']:
            ix=np.array([r[key]=='1' for r in g])
            rec[key]=metrics(z[ix],y[ix])['macro_f1']
        stats.append(rec)
        write(F/(name+'_oof.csv'),[dict(**r,fold=f[i]+1) for i,r in enumerate(predicted(rows,z,1))])
    write(F/'views.csv',stats)
if __name__=='__main__':trial()
