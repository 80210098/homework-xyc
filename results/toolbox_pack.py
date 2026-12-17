from pathlib import Path
from zipfile import ZipFile,ZIP_STORED
root=Path.cwd()
d=root/'PK工具箱'
for k in ('教师数据','日志','预测结果','运行记录'):
    assert not list((d/k).iterdir())
assert [p.name for p in (d/'results').iterdir()]==['full']
assert len(list(d.glob('*.bat')))==7
z=root/'PK工具箱_离线备份_20261213.zip'
with ZipFile(z,'x',ZIP_STORED,allowZip64=True) as f:
    for p in d.rglob('*'):
        if p.name in ('acceptance.py','rehearse.py') or '__pycache__' in p.parts:continue
        f.write(p,p.relative_to(root))
print(z,z.stat().st_size,flush=True)
with ZipFile(z) as f:
    assert not f.testzip()
    print('CRC OK',len(f.namelist()))
