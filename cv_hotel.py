"""Fixed five-fold hotel benchmark over the public development set."""
import hashlib
import json
import unicodedata

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from hotel import DATA, OUT, ROOT, baseline_model, metrics, predicted, read, report, temperature, write

SEED = 42
FOLDS = 5
CV_ROOT = OUT / 'cv5'
CACHE = ROOT / 'vendor' / 'cv5'


def canonical(text):
    return ''.join(unicodedata.normalize('NFKC', text).split()).casefold()


def dataset():
    rows = read(DATA/'train.csv') + read(DATA/'valid.csv')
    if len({r['id'] for r in rows}) != len(rows) or len({canonical(r['review']) for r in rows}) != len(rows):
        raise ValueError('Expected unique IDs and normalized reviews in the development pool')
    labels = np.array([int(r['label']) for r in rows])
    assignment = np.full(len(rows), -1, dtype=int)
    for fold, (_, holdout) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(labels, labels)):
        assignment[holdout] = fold
    table = [dict(id=r['id'], fold=str(fold+1)) for r,fold in zip(rows,assignment,strict=True)]
    path = CV_ROOT/'folds.csv'
    if path.exists() and read(path) != table:
        raise ValueError('Saved fold assignments disagree with the current development pool')
    if not path.exists():
        write(path, table)
    files = {s:hashlib.sha256((DATA/f'{s}.csv').read_bytes()).hexdigest() for s in ('train','valid')}
    config = dict(seed=SEED, splits=FOLDS, split_sha256=files, n=len(rows),
                  order=['train','valid'], fold_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    spec = CV_ROOT/'protocol.json'
    if spec.exists() and json.loads(spec.read_text(encoding='utf-8')) != config:
        raise ValueError('Changed development data, start a separate benchmark')
    if not spec.exists():
        report(spec,config)
    return rows,labels,assignment


def summarize(folder, rows, y, folds, scores):
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError('Missing or nonfinite out-of-fold predictions')
    groups = []
    for k in range(FOLDS):
        ix = folds == k
        groups.append(dict(fold=k+1,**metrics(scores[ix],y[ix])))
    values = np.array([m['macro_f1'] for m in groups])
    summary = dict(mean_macro_f1=float(values.mean()), sample_std=float(values.std(ddof=1)),
                   pooled=metrics(scores,y),folds=groups)
    write(folder/'oof.csv',[dict(**p,fold=int(f)+1) for p,f in zip(predicted(rows,scores,1.),folds,strict=True)])
    report(folder/'summary.json',summary)
    print(folder.name, values, 'mean',values.mean(),'sd',values.std(ddof=1),flush=True)
    return summary


def run_baseline():
    rows,y,folds = dataset()
    texts = np.array([r['review'] for r in rows])
    scores = np.full(len(rows),np.nan)
    calibration = []
    for k in range(FOLDS):
        fit,held = np.flatnonzero(folds!=k),np.flatnonzero(folds==k)
        inner,cal = train_test_split(fit,test_size=.2,random_state=SEED,stratify=y[fit])
        initial = baseline_model().fit(texts[inner],y[inner])
        temp = temperature(initial.decision_function(texts[cal]),y[cal])
        clf = baseline_model().fit(texts[fit],y[fit])
        raw = clf.decision_function(texts[held])
        scores[held] = raw / temp
        calibration.append(dict(fold=k+1,n_inner=len(inner),n_cal=len(cal),temperature=temp,
                                uncalibrated=metrics(raw,y[held])))
        print('TF-IDF',k+1,metrics(scores[held],y[held])['macro_f1'],flush=True)
    summarize(CV_ROOT/'tfidf',rows,y,folds,scores)
    report(CV_ROOT/'tfidf'/'calibration.json',calibration)


if __name__=='__main__':
    run_baseline()
