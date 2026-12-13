"""Five-fold evaluation or development-pool refit of the native reference head."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.model_selection import train_test_split

from cv_hotel import CV_ROOT, FOLDS, SEED, canonical, dataset, summarize
from decision import BASE, OUT, checksum, guest_review, head, load_checkpoint, metrics, report, restore, temperature
from reference_head import fit_scorer, forward_slots
from reference_pool import ReferencePool, ReferenceScorer, cached_features, digest


def subset(rows,ix):
    return [rows[i] for i in ix]


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = torch.device('cuda')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.no_lex:
        config['lex_weight'] = 0.
        config.pop('lex',None)
    if abs(sum(v['weight'] for v in config['views'])-1)>1e-6:
        raise ValueError('View weights must sum to one')
    dest = (OUT if args.refit else CV_ROOT)/args.run
    dest.mkdir(exist_ok=False,parents=True)
    rows,y,folds = dataset()
    if len({canonical(guest_review(r['review'])) for r in rows}) != len(rows):
        raise ValueError('Group identical cleaned reviews before cross-validation')
    model,tok,_ = load_checkpoint(str(BASE))
    model.requires_grad_(False).eval()
    enc = checksum(model.encoder.state_dict().items())
    pristine = {k:v.clone() for k,v in head(model).items()}
    prior = checksum(pristine.items())
    features = cached_features(config,rows,tok,enc)
    model.to(device)
    print('Loaded',len(rows),'reviews',flush=True)
    report(dest/'config.json',dict(reference_pool=config,mode='refit' if args.refit else 'cross_validation',
           python=platform.python_version(),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
           seed=SEED,protocol_sha256=digest(CV_ROOT/'protocol.json'),initial_head_sha256=prior,
           snapshot='1720e3e3357cfe1e281542e223f8273b0890ca34',encoder_sha256=enc))

    def train(ids):
        # Reset every parameter including the scoring channels for every inner and outer fit.
        model.load_state_dict(pristine,strict=False)
        if checksum(head(model).items())!=prior:
            raise ValueError('Scorer did not reset to the snapshot')
        pool = ReferencePool(config,device)
        basis = pool.fit([x[ids] for x in features],subset(rows,ids))
        labels = torch.as_tensor(y[ids],device=device,dtype=torch.float32)
        fit = fit_scorer(model,basis,labels,config['penalty'],config['class_exponent'])
        if checksum(head(model).items())==prior:
            raise ValueError('Unchanged head')
        return pool,fit

    def score(pool,fit,ids):
        x = pool.transform([t[ids] for t in features],subset(rows,ids))
        return (forward_slots(model,x)+fit['intercept']).cpu().numpy().astype(np.float64)

    scores = np.full(len(rows),np.nan)
    seen = np.zeros(len(rows),int)
    for k in range(1 if args.refit else FOLDS):
        train_ids = np.arange(len(rows)) if args.refit else np.flatnonzero(folds!=k)
        folder = dest if args.refit else dest/f'fold{k+1}'
        folder.mkdir(exist_ok=True)
        inner,cal = train_test_split(train_ids,test_size=.2,random_state=SEED,stratify=y[train_ids])
        inner_pool,inner_fit = train(inner)
        raw = score(inner_pool,inner_fit,cal)
        temp = temperature(raw,y[cal])
        print('Inner',k+1,'temperature',temp,'loss',inner_fit['loss'][-1],flush=True)
        del inner_pool
        torch.cuda.empty_cache()
        pool,fit = train(train_ids)
        if checksum(model.encoder.state_dict().items())!=enc:
            raise RuntimeError('Frozen encoder changed')
        save_file({n:v.cpu().contiguous() for n,v in head(model).items()},str(folder/'head.safetensors'))
        metadata = dict(reference_pool=config,fit=fit,temperature=temp,n_train=len(train_ids),
                        encoder_sha256=enc,trained_head_sha256=checksum(head(model).items()),
                        calibration=dict(n_train=len(inner),n_valid=len(cal),fit=inner_fit,
                                         before=metrics(raw,y[cal]),after=metrics(raw,y[cal],temp)))
        if args.refit:
            pool.save(folder)
            files = ['head.safetensors','references.safetensors']
            if config.get('lex_weight'):
                files.append('vocab.json')
            metadata['sha256'] = {name:digest(folder/name) for name in files}
            check = score(pool,fit,train_ids[:8])
            del pool
        model.load_state_dict(pristine,strict=False)
        restore(model,folder)
        if checksum(head(model).items())!=metadata['trained_head_sha256']:
            raise ValueError('Failed to reload native head')
        if args.refit:
            reader = ReferenceScorer(model,tok,device,metadata,folder)
            live = reader.predict([dict(review=r['review']) for r in rows[:8]])
            np.testing.assert_allclose(live,check,atol=.01,rtol=.001)
            metadata['reload_max_abs_diff'] = float(abs(live-check).max())
            report(folder/'metrics.json',metadata)
            print('Refitted',folder,'reload difference',metadata['reload_max_abs_diff'],flush=True)
            return
        held = np.flatnonzero(folds==k)
        if np.intersect1d(held,np.union1d(inner,cal)).size or not np.array_equal(np.union1d(inner,cal),train_ids):
            raise ValueError('Overlapping training/calibration and outer evaluation')
        pred = score(pool,fit,held)
        del pool
        scores[held] = pred/temp
        seen[held] += 1
        metadata.update(fold=k+1,uncalibrated=metrics(pred,y[held]),held_out=metrics(scores[held],y[held]))
        report(folder/'metrics.json',metadata)
        print('Fold',k+1,metadata['held_out'],flush=True)
    if not (seen==1).all():
        raise ValueError('Every review must be held out exactly once')
    summarize(dest,rows,y,folds,scores)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--refit',action='store_true',help='Refit on all development examples after CV')
    p.add_argument('--no-lex',action='store_true',help='Ablate character features, retaining the same Laya views')
    run(p.parse_args())
