"""Average compatible native decision heads and verify the result with the offline evaluator."""
import argparse
import json

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from decision import (BASE, DATA, OUT, configure_features, configure_pool, checksum, load_checkpoint,
                      metrics, predicted, read, report, restore, score_rows, temperature, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if len(args.runs) < 2 or len(set(args.runs)) != len(args.runs):
        parser.error('supply at least two distinct trained heads')
    output = OUT / args.run
    sources = [OUT / name for name in args.runs]
    metadata = [json.loads((s/'metrics.json').read_text(encoding='utf-8')) for s in sources]
    def signature(m):
        return (m.get('prompts',[m.get('prompt','original')]), m.get('features','last'),
                m.get('pool_markers',False), m['encoder_sha256'])
    if any(signature(m) != signature(metadata[0]) for m in metadata):
        parser.error('averaging requires compatible views, representation and frozen encoder')
    prompts, representation, pool, expected = signature(metadata[0])
    states = [load_file(str(s/'head.safetensors')) for s in sources]
    if any(state.keys()!=states[0].keys() for state in states):
        raise ValueError('incompatible native heads')
    averaged = {k:torch.stack([s[k] for s in states]).mean(0) for k in states[0]}
    output.mkdir(exist_ok=False)
    save_file(averaged, str(output/'head.safetensors'))
    del averaged, states
    model, tok, _ = load_checkpoint(str(BASE))
    if checksum(model.encoder.state_dict().items()) != expected:
        raise ValueError('incorrect frozen encoder')
    restore(model, output)
    configure_features(model, representation)
    if pool:
        configure_pool(model, tok)
    rows = read(DATA/'valid.csv')
    gold = np.array([int(r['label']) for r in rows])
    margins = score_rows(model.to(args.device),tok,rows,torch.device(args.device),prompts)
    temp = temperature(margins,gold)
    write(output/'valid_predictions.csv',predicted(rows,margins,temp))
    report(output/'config.json',dict(runs=args.runs, averaging='uniform parameter mean'))
    report(output/'metrics.json',dict(temperature=temp, prompts=prompts, features=representation, pool_markers=pool,
           valid=metrics(margins,gold,temp),uncalibrated=metrics(margins,gold),encoder_sha256=expected))
    print('Reloaded validation macro F1',metrics(margins,gold,temp)['macro_f1'],flush=True)


if __name__ == '__main__':
    main()
