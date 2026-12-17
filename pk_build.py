from pathlib import Path
import shutil,sys,csv,json,hashlib
P=Path('PK_rehearsal')
P.mkdir()
Q=Path(sys.base_prefix)
rt=P/'runtime'
rt.mkdir()
for p in Q.iterdir():
    if p.suffix.lower() in ('.dll','.txt') or p.name=='python.exe':shutil.copy2(p,rt)
for name in ['Lib','DLLs']:
    shutil.copytree(Q/name,rt/name,ignore=shutil.ignore_patterns('site-packages','__pycache__'))
shutil.copytree(Path(sys.prefix)/'Lib/site-packages',rt/'Lib/site-packages',ignore=shutil.ignore_patterns('__pycache__','pip','pip-*.dist-info'))
for p in ['demo.py','demo.html','decision.py','hotel.py','requirements.txt','data/probes.csv','results/full/head.safetensors','results/full/metrics.json']:
    (P/p).parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(p,P/p)
shutil.copytree('vendor/laya',P/'vendor/laya',ignore=shutil.ignore_patterns('.cache'))
def put(p,s): (P/p).write_text(s,encoding='utf8')
put('demo.py',(P/'demo.py').read_text(encoding='utf8').replace("default='gpu_weighted'","default='full'"))
put('demo.html',(P/'demo.html').read_text(encoding='utf8').replace('<body>','<body><div style="text-align:center;background:#fff1bc;color:#402900;padding:8px">公开数据演练 · 原生头 full · 未接入教师接口</div>'))
with open(P/'input.csv','w',encoding='utf-8-sig',newline='') as o:
    w=csv.DictWriter(o,fieldnames=['id','review'],extrasaction='ignore')
    w.writeheader()
    w.writerows(csv.DictReader(open('data/probes.csv',encoding='utf-8-sig')))
put('offline.py',"""import sys,os,ipaddress,hashlib,json
from pathlib import Path
def guard(event,args):
    if event=='socket.connect' or event=='socket.getaddrinfo':
        address=args[1][0] if event=='socket.connect' else args[0]
        if address!='localhost' and not ipaddress.ip_address(address).is_loopback:
            raise PermissionError('Offline demo')
sys.addaudithook(guard)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
for p,h in json.loads(Path('weights.json').read_text()).items():
    with open(p,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=h: raise RuntimeError(p)
if sys.argv[1]=='web':
    del sys.argv[1]
    import demo
    demo.main()
else:
    import decision as d
    import datetime
    src=Path(sys.argv[2] if len(sys.argv)>2 else 'input.csv')
    dst=Path('predictions_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.csv')
    rows=d.read(src)
    if not rows or any(not r.get('review','').strip() for r in rows):raise ValueError('Missing review')
    sys.argv=['decision.py','predict','--run','full','--device','cuda','--input',str(src),'--output',str(dst)]
    d.main()
    print(dst)
""")
put('weights.json',json.dumps({p.relative_to(P).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for f in ('vendor','results') for p in (P/f).rglob('*') if p.is_file()}))
for file,cmd in [('start_demo','web'),('predict','csv')]:
    put(file+'.bat','@echo off\ncd /d "%~dp0"\nsetlocal\nset PYTHONUTF8=1\nset OMP_NUM_THREADS=1\nset OPENBLAS_NUM_THREADS=1\nruntime\\python.exe -E -s -B -X utf8 offline.py '+cmd+' %*\nif errorlevel 1 exit /b 1\n')
put('README.txt','仅供公开预演。Windows x64 + NVIDIA 驱动。双击 start_demo.bat 启动网页，Ctrl+C 停止。将 UTF-8 CSV 拖到 predict.bat 或双击处理 input.csv。输入 review，可带 id。输出 predictions_时间.csv，id,label,confidence，0负1正。禁止当作正式模型。')
print('built',flush=True)
