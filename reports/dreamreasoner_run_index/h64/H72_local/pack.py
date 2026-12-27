import csv,hashlib,zipfile,shutil
from pathlib import Path
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(n):
 with open(n+'.csv') as h:return list(csv.DictReader(h))
assert len(list(Path('runs').glob('*.pt')))==108
spl=read('splits')
assert len(spl)==108
for b in spl:
 assert not set(b['used'].split())&set(b['test_ids'].split())
 for s in spl:
  if (s['seed'],s['run'])==(b['seed'],b['run']) and int(s['size'])<=int(b['size']):
   assert s['assigned'].split()==b['assigned'].split()[:int(s['size'])]
assert len(read('curves'))==864 and len(read('policies'))==5184
assert 'COMPLETE' in Path('score.log').read_text()
assert Path('H72.html').read_text(encoding='utf8').count('<svg')==4
assert len(read('verification'))==1296
assert sha(Path('events.csv'))==sha(Path('rechecked.csv'))
files=sorted(p for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['SHA256.txt','rechecked.csv'])
sums={p.as_posix():sha(p) for p in files}
Path('SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
out=Path.home()/'Downloads/H72_Offline_52.zip'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for k in [*sums,'SHA256.txt']:z.write(k)
with zipfile.ZipFile(out) as z:
 for k,v in sums.items():
  with z.open(k) as h:assert hashlib.file_digest(h,'sha256').hexdigest()==v
 assert z.read('SHA256.txt')==Path('SHA256.txt').read_bytes()
 print(len(z.namelist()),out,out.stat().st_size,sha(out))
shutil.copyfile('H72.html',out.with_suffix('.html'))
