from pathlib import Path
import zipfile,hashlib
root=Path('PK_rehearsal')
dest=Path('PK_rehearsal.zip')
with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in root.rglob('*'):
        if p.is_file() and not p.name.startswith('predictions_') and '__pycache__' not in p.parts:
            z.write(p)
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    print(len(z.namelist()),dest.stat().st_size)
with dest.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
Path('results/pk_final/package.sha256').write_text(h+'  '+dest.name)
print(h)
