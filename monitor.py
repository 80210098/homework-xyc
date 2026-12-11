"""Watch the existing training service until it exits."""
import json
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parent
output = root / 'results/full'
previous = None
while True:
    state = subprocess.run(['systemctl', '--user', 'is-active', 'xyc-laya-full'],
                           capture_output=True, text=True).stdout.strip()
    lines = (output / 'train.log').read_text().splitlines()
    current = (state, lines[-1] if lines else 'starting')
    if current != previous:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), *current, flush=True)
        previous = current
    if state not in ('active', 'activating', 'deactivating'):
        metrics = output / 'metrics.json'
        if metrics.exists():
            result = json.loads(metrics.read_text())
            baseline = json.loads((root / 'results/baseline/metrics.json').read_text())
            print(json.dumps({'metrics': result, 'macro_f1_delta_pp':
                  100 * (result['valid']['macro_f1'] - baseline['valid']['macro_f1']),
                  'head_exists': (output / 'head.safetensors').exists()},
                  ensure_ascii=False, indent=2), flush=True)
        else:
            print('Training exited without metrics; inspect train.log.', flush=True)
        break
    time.sleep(30)
