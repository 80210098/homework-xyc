import sys,os,ipaddress,hashlib,json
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
