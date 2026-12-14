import os,sys,ipaddress
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sys.path.extend(str(p.resolve()) for p in Path('wheels').glob('*.whl'))
def guard(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
        addr=args[0] if event=='socket.getaddrinfo' else args[1][0]
        if addr not in ('localhost','127.0.0.1','::1'):raise PermissionError('PK 离线限制已阻止外部连接')
sys.addaudithook(guard)
