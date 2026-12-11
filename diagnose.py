import sys

import joblib
from hotel import DATA, OUT, predicted, read, report, write


def summarize(rows, predictions):
    grouped = {}
    for row, prediction in zip(rows,predictions,strict=True):
        assert str(row['id']) == str(prediction['id'])
        grouped.setdefault(row['pair'], []).append(int(row['label']) == int(prediction['label']))
    return {'correct_pairs':sum(all(result) for result in grouped.values()), 'pairs':len(grouped),
            'both_correct':{pair:all(result) for pair,result in grouped.items()}}


if __name__ == '__main__':
    rows = read(DATA/'probes.csv')
    run = sys.argv[1] if len(sys.argv)>1 else 'baseline'
    dest = OUT/run
    if run == 'baseline':
        model,temp = joblib.load(dest/'model.joblib')
        predictions = predicted(rows,model.decision_function([row['review'] for row in rows]),temp)
        write(dest/'probes.csv',predictions)
    else:
        predictions = read(dest/'probes.csv')
    report(dest/'probes.json',summarize(rows,predictions))
