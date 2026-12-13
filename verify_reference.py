"""Check the offline refit on diagnostic sentences, independent of any CV cache."""
import argparse
import json
import time

import numpy as np
import torch

from decision import BASE, checksum, head, load_checkpoint, restore
from diagnose import summarize
from hotel import DATA, OUT, predicted, read, report
from reference_pool import ReferenceScorer, digest

EXPECTED_MODEL = '9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204'


def verify(run, device):
    torch.set_num_threads(1)
    dest = OUT/run
    metadata = json.loads((dest/'metrics.json').read_text(encoding='utf-8'))
    config = json.loads((dest/'config.json').read_text(encoding='utf-8'))
    if config['mode']!='refit' or config['reference_pool']!=metadata['reference_pool']:
        raise ValueError('Expected a matching full-development refit')
    if digest(BASE/'model.safetensors')!=EXPECTED_MODEL:
        raise ValueError('Unexpected Laya snapshot')
    model,tok,_ = load_checkpoint(str(BASE))
    if checksum(head(model).items())!=config['initial_head_sha256']:
        raise ValueError('Snapshot head mismatch')
    restore(model,dest)
    if checksum(head(model).items())!=metadata['trained_head_sha256']:
        raise ValueError('Trained head mismatch')
    scorer = ReferenceScorer(model.to(device),tok,device,metadata,dest)
    gold = read(DATA/'probes.csv')
    cli = read(dest/'probes.csv')
    if [r['id'] for r in cli]!=[r['id'] for r in gold]:
        raise ValueError('Unexpected prediction order')
    # Neither labels, ids nor pair annotations are given to the scorer.
    rows = [dict(review=r['review']) for r in gold]
    scorer.predict(rows[:1])
    start = time.perf_counter()
    single = np.array([scorer.predict([r])[0] for r in rows])
    latency = (time.perf_counter()-start)*1000/len(rows)
    order = np.random.default_rng(42).permutation(len(rows))
    shuffled = scorer.predict([rows[i] for i in order])[np.argsort(order)]
    errors = {}
    for mode,values in [('single',single),('shuffled',shuffled)]:
        output = predicted(rows,values,metadata['temperature'])
        np.testing.assert_array_equal([int(r['label']) for r in cli],[r['label'] for r in output])
        a = np.array([float(r['confidence']) for r in cli])
        b = np.array([r['confidence'] for r in output])
        if not np.isfinite(values).all() or not ((a>=.5)&(a<=1.)).all():
            raise ValueError('Nonfinite scores or invalid confidence')
        np.testing.assert_allclose(a,b,rtol=0,atol=5e-4)
        errors[mode] = float(np.max(np.abs(a-b)))
    failures = [r['id'] for r,p in zip(gold,cli,strict=True) if r['label']!=p['label']]
    result = dict(snapshot_sha256=EXPECTED_MODEL,device=str(device),probe_count=len(gold),
                  correct=len(gold)-len(failures),incorrect_ids=failures,pair_results=summarize(gold,cli),
                  max_confidence_delta_vs_cli=errors,probe_single_ms_warm=latency,
                  deployment_bytes=sum((dest/name).stat().st_size for name in [*metadata['sha256'],'metrics.json']))
    report(dest/'replay.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--device',default='cuda')
    args = parser.parse_args()
    verify(args.run,torch.device(args.device))
