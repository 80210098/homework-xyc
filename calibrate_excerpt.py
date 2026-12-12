"""Calibrate one native decision head on full reviews and excerpts of the same review."""
import argparse
import hashlib
import json
import shutil

import numpy as np
import torch

from decision import (BASE, DATA, EXCERPTS, OUT, configure_features, configure_pool, guest_review, load_checkpoint,
                      metrics, predicted, read, report, restore, score_reviews, temperature, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--weight', type=float, default=.2)
    parser.add_argument('--kind',choices=EXCERPTS,default='verdict')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not 0 <= args.weight <= 1:
        parser.error('weight must be between zero and one')
    src = OUT/args.source
    dst = OUT/args.run
    if dst.exists():
        parser.error('choose a fresh run name')
    source = json.loads((src/'metrics.json').read_text(encoding='utf-8'))
    model, tok, _ = load_checkpoint(str(BASE))
    restore(model,src)
    configure_features(model,source.get('features','last'))
    if source.get('pool_markers'):
        configure_pool(model,tok)
    prompts = source.get('prompts',[source.get('prompt','original')])
    rows = read(DATA/'valid.csv')
    gold = np.array([int(r['label']) for r in rows])
    margins = score_reviews(model.to(args.device),tok,rows,torch.device(args.device),prompts,args.weight,args.kind)
    temp = temperature(margins,gold)
    dst.mkdir()
    shutil.copy2(src/'head.safetensors',dst/'head.safetensors')
    texts = [guest_review(r['review']) for r in rows]
    metadata = {k:source[k] for k in ('encoder_sha256','features','pool_markers') if k in source}
    report(dst/'config.json',dict(source=args.source,excerpt_kind=args.kind,excerpt_weight=args.weight,
           valid_sha256=hashlib.sha256((DATA/'valid.csv').read_bytes()).hexdigest(),
           head_sha256=hashlib.sha256((dst/'head.safetensors').read_bytes()).hexdigest()))
    report(dst/'metrics.json',dict(**metadata, prompts=prompts, excerpt_kind=args.kind, excerpt_weight=args.weight, temperature=temp,
           n_valid=len(rows), excerpted_valid=sum(EXCERPTS[args.kind](t)!=t for t in texts),
           valid=metrics(margins,gold,temp), uncalibrated=metrics(margins,gold)))
    write(dst/'valid_predictions.csv',predicted(rows,margins,temp))
    print('Validation macro F1',metrics(margins,gold,temp)['macro_f1'],flush=True)


if __name__=='__main__':
    main()
