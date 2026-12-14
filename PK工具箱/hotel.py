"""Local rehearsal: deterministic data split, calibration, metrics and baseline."""
import csv
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'results'


def read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare():
    source = DATA / 'raw/hotels.csv'
    raw = read(source)
    unique, labels = {}, {}
    for index, row in enumerate(raw):
        text = row['review'].strip()
        if not text:
            continue
        if row['label'] not in ('0', '1'):
            raise ValueError(row['label'])
        key = ''.join(unicodedata.normalize('NFKC', text).split()).casefold()
        labels.setdefault(key, set()).add(row['label'])
        unique.setdefault(key, dict(id=index, review=text, label=row['label']))
    clean = [row for key, row in unique.items() if len(labels[key]) == 1]

    def split(rows, frac):
        return train_test_split(rows, test_size=frac, random_state=42,
                                stratify=[row['label'] for row in rows])

    train, rest = split(clean, 0.3)
    valid, test = split(rest, 0.5)
    for name, rows in [('train', train), ('valid', valid), ('test', test)]:
        write(DATA / f'{name}.csv', rows)
    report(DATA / 'manifest.json', dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
           raw=len(raw), unique_unambiguous=len(clean), conflicting_groups=sum(len(group)>1 for group in labels.values()),
           train=len(train), valid=len(valid), test=len(test), seed=42, status='public rehearsal'))


def temperature(scores, gold):
    signed = (1 - 2 * np.asarray(gold, dtype=float)) * scores
    objective = lambda log_temp: np.logaddexp(0, signed / np.exp(log_temp)).mean()
    return float(np.exp(minimize_scalar(objective, bounds=(-4, 4), method='bounded').x))


def metrics(scores, gold, temp=1.):
    pred = (scores > 0).astype(int)
    confidence = expit(abs(scores) / temp)
    bins = np.minimum((15 * confidence).astype(int), 14)
    correct = pred == gold
    ece = sum(abs((confidence[bins == idx] - correct[bins == idx]).sum()) for idx in range(15)) / len(pred)
    return dict(n=len(pred), accuracy=accuracy_score(gold, pred), macro_f1=f1_score(gold, pred, labels=[0,1], average='macro', zero_division=0),
                recall_neg_pos=recall_score(gold, pred, labels=[0,1], average=None, zero_division=0).tolist(),
                ece15=float(ece), confusion_neg_pos=confusion_matrix(gold, pred, labels=[0,1]).tolist())


def predicted(rows, scores, temp):
    return [dict(id=row.get('id', index), label=int(score > 0), confidence=float(expit(abs(score)/temp)))
            for index, (row, score) in enumerate(zip(rows, scores, strict=True))]


def baseline_model():
    return make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(1,3), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=4, max_iter=500, solver='liblinear', random_state=42))


def training_agreement():
    from sklearn.model_selection import StratifiedKFold

    path = DATA/'train.csv'
    rows = read(path)
    texts = np.array([row['review'] for row in rows])
    labels = np.array([int(row['label']) for row in rows])
    confidence = np.empty(len(rows))
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    for fit, held in folds.split(texts, labels):
        model = baseline_model().fit(texts[fit], labels[fit])
        logits = model.decision_function(texts[held])
        confidence[held] = expit((2*labels[held]-1)*logits)
    report(ROOT/'vendor/train_agreement.json', dict(train_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
           confidence=confidence.tolist()))


def baseline():
    train, valid, test = (read(DATA / f'{name}.csv') for name in ('train','valid','test'))
    model = baseline_model()
    model.fit([row['review'] for row in train], [int(row['label']) for row in train])
    scores = lambda rows: model.decision_function([row['review'] for row in rows])
    gold = lambda rows: np.array([int(row['label']) for row in rows])
    temp = temperature(scores(valid), gold(valid))
    result = dict(temperature=temp, valid=metrics(scores(valid),gold(valid),temp))
    started = time.perf_counter()
    single = np.array([scores([row])[0] for row in test])
    result['single_ms_warm'] = 1000*(time.perf_counter()-started)/len(test)
    result.update(test=metrics(single,gold(test),temp),test_uncalibrated=metrics(single,gold(test)))
    write(OUT / 'baseline/test_predictions.csv', predicted(test,single,temp))
    report(OUT / 'baseline/metrics.json', result)
    joblib.dump((model,temp),OUT / 'baseline/model.joblib')
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['baseline']:
        baseline()
    elif sys.argv[1:] == ['training-agreement']:
        training_agreement()
    else:
        sys.exit('usage: hotel.py {prepare|baseline|training-agreement}')
