"""Check OOF alignment and compare paired results under the locked CV protocol."""
import argparse
import json
import re

import numpy as np
from scipy.special import logit
from sklearn.metrics import f1_score

from cv_hotel import CV_ROOT, FOLDS, SEED, dataset
from hotel import metrics, read, report

NEGATION = r'不|没|无|未|别|勿|并非|毫无|从未|难以'
CONTRAST = r'但|然而|不过|可是|虽然|尽管|却|只是|反而|美中不足|可惜|遗憾'


def verify(name,rows,y,folds):
    folder = CV_ROOT/name
    table = read(folder/'oof.csv')
    by_id = {r['id']:r for r in table}
    if len(table)!=len(rows) or set(by_id)!={r['id'] for r in rows}:
        raise ValueError('Expected exactly one out-of-fold prediction per review')
    ordered = [by_id[r['id']] for r in rows]
    np.testing.assert_array_equal([int(r['fold'])-1 for r in ordered],folds)
    pred = np.array([int(r['label']) for r in ordered])
    confidence = np.array([float(r['confidence']) for r in ordered])
    if not np.isin(pred,[0,1]).all() or not ((confidence>=.5)&(confidence<=1)).all():
        raise ValueError('Invalid binary predictions or confidence')
    margins = (2*pred-1)*np.maximum(1e-15,logit(confidence))
    summary = json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    values = []
    for k in range(FOLDS):
        idx = folds==k
        recomputed = metrics(margins[idx],y[idx])
        reference = summary['folds'][k]
        for key,value in recomputed.items():
            np.testing.assert_allclose(reference[key],value,rtol=0,atol=1e-12)
        values.append(recomputed['macro_f1'])
    np.testing.assert_allclose([np.mean(values),np.std(values,ddof=1)],
                               [summary['mean_macro_f1'],summary['sample_std']],rtol=0,atol=1e-12)
    return pred,np.array(values)


def paired_intervals(y,folds,base,new):
    # Multinomial resampling of the four observed prediction pairs in each
    # (fold, class) stratum is equivalent to resampling the original rows.
    rng = np.random.default_rng(SEED)
    draws = 10000
    scores, deltas = [], []
    for k in range(FOLDS):
        by_class = []
        for label in range(2):
            mask = (folds==k)&(y==label)
            counts = np.bincount(2*base[mask]+new[mask],minlength=4)
            by_class.append(rng.multinomial(counts.sum(),counts/counts.sum(),size=draws).reshape(draws,2,2))
        def macro(axis):
            tn,fp = by_class[0].sum(axis).T
            fn,tp = by_class[1].sum(axis).T
            return tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)
        scores.append(macro(1))
        deltas.append(scores[-1]-macro(2))
    def interval(draws_by_fold):
        return np.quantile(np.mean(draws_by_fold,axis=0),[.025,.975]).tolist()
    return interval(scores),interval(deltas)


def ablation(name,control,rows,y,folds,pred,scores):
    def config(run):
        return json.loads((CV_ROOT/run/'config.json').read_text(encoding='utf-8'))
    full, reduced = config(name),config(control)
    for key in ('mode','seed','protocol_sha256','initial_head_sha256','encoder_sha256','snapshot'):
        if full[key]!=reduced[key]:
            raise ValueError(f'Mismatched {key} in ablation')
    pool = dict(full['reference_pool'])
    if not pool.get('lex_weight'):
        raise ValueError('Expected character features in the full model')
    pool['lex_weight'] = 0.
    pool.pop('lex',None)
    if pool!=reduced['reference_pool']:
        raise ValueError('Expected only the character features to differ')
    base,values = verify(control,rows,y,folds)
    return dict(control=control,control_mean=float(values.mean()),full_mean=float(scores.mean()),
                mean_delta=float(np.mean(scores-values)),fold_deltas=(scores-values).tolist(),
                paired_bootstrap_95=paired_intervals(y,folds,base,pred)[1],
                fixed=int(((base!=y)&(pred==y)).sum()),broken=int(((base==y)&(pred!=y)).sum()))


def compare(name,without_lex=None):
    rows,y,folds = dataset()
    base,b = verify('tfidf',rows,y,folds)
    new,a = verify(name,rows,y,folds)
    neg = np.array([bool(re.search(NEGATION,r['review'])) for r in rows])
    turn = np.array([bool(re.search(CONTRAST,r['review'])) for r in rows])
    groups = {}
    for key,ix in [('all',np.ones(len(y),bool)),('neither',~neg&~turn),
                   ('negation_only',neg&~turn),('contrast_only',~neg&turn),('both',neg&turn)]:
        def macro(pred):
            return f1_score(y[ix],pred[ix],labels=[0,1],average='macro',zero_division=0)
        groups[key] = dict(n=int(ix.sum()),n_neg=int((ix&(y==0)).sum()),tfidf=macro(base),candidate=macro(new),
                           fixed=int((ix&(base!=y)&(new==y)).sum()),broken=int((ix&(base==y)&(new!=y)).sum()))
    score_ci,delta_ci = paired_intervals(y,folds,base,new)
    result = dict(baseline='tfidf',candidate=name,verified_oof_rows=len(rows),
                  mean_delta=float((a-b).mean()),fold_deltas=(a-b).tolist(),
                  candidate_mean_bootstrap_95=score_ci,paired_bootstrap_95=delta_ci,
                  resampling='10000 draws within fold and class, fixed OOF predictions; excludes retraining and model selection',
                  negation_pattern=NEGATION,contrast_pattern=CONTRAST,pooled_keyword_groups=groups)
    if without_lex:
        result['character_ablation'] = ablation(name,without_lex,rows,y,folds,new,a)
    report(CV_ROOT/name/'comparison.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True)
    parser.add_argument('--without-lex',help='Matched five-fold run trained with --no-lex')
    args = parser.parse_args()
    compare(args.run,args.without_lex)
