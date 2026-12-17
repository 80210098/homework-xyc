import subprocess as sp,time,json,csv,urllib.request as u,sys
from pathlib import Path
P=Path('PK_rehearsal')
D=Path('results/pk_final')
D.mkdir(exist_ok=True)
for root,port in [(Path('.'),18874),(P,18875)]:
    url=f'http://127.0.0.1:{port}'
    opener=u.build_opener(u.ProxyHandler({}))
    def req(path,data=None):
        q=u.Request(url+path,json.dumps(dict(text=data)).encode() if data else None,{'Origin':url,'Content-Type':'application/json'})
        with opener.open(q,timeout=30) as res:return res.read()
    with open(D/f'web{port}.log','w') as log:
        proc=sp.Popen(['cmd.exe','/c','start_demo.bat','--no-browser','--port',str(port),'--device','cuda','--run','full'],cwd=root,stdout=log,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
        try:
            for _ in range(450):
                if proc.poll()!=None:raise RuntimeError('launcher failed')
                try: data=json.loads(req('/info')); break
                except OSError:time.sleep(1)
            assert data['device']=='CUDA' and not data['replay'] and b'api(' in req('/')
            rows=json.loads(req('/csv',(P/'input.csv').read_text(encoding='utf8')))
            pred=list(csv.DictReader(next(P.glob('predictions_*.csv')).open()))
            assert len(rows)==len(pred)==12 and list(pred[0])==['id','label','confidence']
            results=[]
            for row,ref in zip(rows,pred):
                r=json.loads(req('/infer',row['review']))
                assert row['id']==ref['id'] and int(ref['label'])==r['label'] and .5<=r['confidence']<=1
                results.append(r)
            (D/f'web{port}.json').write_text(json.dumps(results))
            print(port,'ok',flush=True)
        finally:
            if proc.poll()==None:sp.run(['taskkill','/T','/F','/PID',str(proc.pid)])

