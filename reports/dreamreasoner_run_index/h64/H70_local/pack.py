import csv,hashlib,zipfile
from pathlib import Path
O=Path(__file__).resolve().parent
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
files=[p for p in sorted(O.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['SHA256.txt','candidates.npy']]
assert len(list((O/'weights').glob('*.pt')))==108
sums={p.relative_to(O).as_posix():sha(p) for p in files}
(O/'SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
out=Path.home()/'Downloads/H70_ABCD_EF_52.zip'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for k in [*sums,'SHA256.txt']:z.write(O/k,k)
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in sums.items())
 print(out,len(z.namelist()),out.stat().st_size,sha(out))
