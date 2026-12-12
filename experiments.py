"""Run controlled full-data experiments sequentially without a scheduler."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prefix', default='gpu')
    parser.add_argument('--cached', action='store_true',
                        help='Reuse frozen encoder outputs for the same three head-training runs')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not args.prefix or Path(args.prefix).name != args.prefix:
        parser.error('prefix must be a non-empty directory name, not a path')
    experiments = [('control', []), ('accum8', ['--grad-accum','8']),
                   ('lr3e5', ['--head-lr','0.00003'])]
    for name, options in experiments:
        directory = root/'results'/f'{args.prefix}_{name}'
        if (directory/'metrics.json').exists():
            print('Already complete:',directory.name,flush=True)
            continue
        if directory.exists():
            parser.error(f'incomplete run {directory}; choose a new --prefix or archive the directory')
        directory.mkdir(parents=True)
        print('Starting',directory.name,flush=True)
        trainer = ([str(root/'cached_train.py'), '--train-metrics']
                   if args.cached else [str(root/'decision.py'), 'train'])
        with (directory/'train.log').open('x') as stream:
            subprocess.run([sys.executable,'-u',*trainer,'--run',directory.name,
                            '--device',args.device,'--epochs','2',*options],cwd=root,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('Completed',directory.name,flush=True)
    summary = {}
    for name in ['baseline','full',*[f'{args.prefix}_{name}' for name,_ in experiments]]:
        metrics = json.loads((root/'results'/name/'metrics.json').read_text())
        summary[name] = metrics['valid']
    target = root/'results'/f'{args.prefix}_summary.json'
    target.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
