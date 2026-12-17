import reference_pool as rp
import torch
import round2
def joint(cfg,rows,model,tok,device):
    assert len(rows)==1 and rp.prompts(cfg)==['guest','guest_flip']
    a,p=rp.prepare_inputs(tok,rows,'guest')
    b,q=rp.prepare_inputs(tok,rows,'guest_flip')
    assert p==q
    batch=rp.collate_items([a+b],tok.pad_token_id)
    mask=batch['attention_mask'].to(device)
    output=model.encoder(input_ids=batch['input_ids'].to(device),attention_mask=mask,output_hidden_states=True)
    x=rp.summarize_layers(output,batch,mask,p,False).half()
    x[1,:,rp.POOL.index('markers')].neg_()
    arr=x.cpu().numpy()
    return rp.assemble(cfg,{'guest':arr[:1],'guest_flip':arr[1:]})
rp.live_features=joint
import pathlib
src=pathlib.Path('round2_check.py').read_text(encoding='utf8')
exec(src[:src.index('results={}')] + src[src.index('@torch.no_grad()'):].replace('live.json','joint.json'))
