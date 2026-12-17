"""Run from repository root: .venv\Scripts\python.exe -u base_valid.py"""
import datetime, hashlib, json, logging, platform, subprocess, time
from importlib.metadata import version
from pathlib import Path
import decision as d
import numpy as np
import torch

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

@torch.no_grad()
def main():
    out = d.OUT / datetime.datetime.now().strftime('base4070_%Y%m%d_%H%M%S')
    out.mkdir()
    logging.basicConfig(filename=out/'run.log', format='%(asctime)s %(message)s', level=logging.INFO)
    logging.getLogger().addHandler(logging.StreamHandler())
    logging.info(str(out))
    both = ['guest','guest_flip']
    cases = dict(original=(['original'],0), guest=(['guest'],0), dual=(both,0), opening=(both,.4))
    rows = d.read(d.DATA/'valid.csv')
    assert len(rows)==len(set(r['id'] for r in rows))==1165
    gold = np.array([int(r['label']) for r in rows])
    weights = digest(d.BASE/'model.safetensors')
    assert weights=='9d628fd971b700382ac6f65920a86f149777b2e748e0c955fb3b19695aa8f204'
    torch.manual_seed(42)
    device=torch.device('cuda')
    d.report(out/'runtime.json',dict(cases=cases,seed=42,limit=d.LIMIT,python=platform.python_version(),
        packages={p:version(p) for p in ['torch','laya','numpy','scikit-learn','transformers']},
        gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,weights=weights,
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        sha256={p.name:digest(p) for p in [Path(__file__),Path('decision.py'),Path('hotel.py'),d.DATA/'valid.csv']}))
    model,tok,_=d.load_checkpoint(str(d.BASE))
    model.to(device).eval().requires_grad_(False)
    summary={}
    for name,(prompts,w) in cases.items():
        logging.info(name)
        def score(row):
            return d.score_reviews(model,tok,[{'review':row['review']}],device,prompts,w,'opening')[0]
        score(rows[0])
        start=time.perf_counter()
        scores=np.array([score(r) for r in rows])
        ms=(time.perf_counter()-start)*1000/len(rows)
        assert np.isfinite(scores).all()
        temp=d.temperature(scores,gold)
        result=dict(uncalibrated=d.metrics(scores,gold),temperature=temp,
                    calibrated=d.metrics(scores,gold,temp),single_ms_warm=ms)
        d.write(out/(name+'.csv'),d.predicted(rows,scores,1))
        d.write(out/(name+'_calibrated.csv'),d.predicted(rows,scores,temp))
        np.save(out/(name+'.npy'),scores)
        d.report(out/(name+'.metrics.json'),result)
        summary[name]=result
        logging.info(result)
    for key in ['weighted','opening']:
        path=d.OUT/'4070_check'/(key+'_valid.metrics.json')
        summary['gpu_'+key]=json.loads(path.read_text())
    d.report(out/'comparison.json',summary)
    logging.info('done')

if __name__=='__main__':
    try:
        main()
    except Exception:
        logging.exception('failed')
        raise
