import csv,hashlib,zipfile,sys
from pathlib import Path
def read(n):return list(csv.DictReader(open(n+'.csv')))
rows=read('metrics')
assert len(rows)==6408
d={(x['part'],x['group'],x['source'],x['target'],x['model'],x['policy']):x for x in rows}
assert len(d)==len(rows)
for r in rows:
 assert int(r['net'])==int(r['pure_fixed'])+int(r['mixed_fixed'])-int(r['lost'])
 assert int(r['swaps'])==int(r['net'])+2*int(r['lost'])+int(r['neutral'])
n=0
for r in read('../H70_local/metrics'):
 if r['model']=='K4V4':continue
 b=d[r['part'],r['group'],r['source'],r['target'],r['model'],'p50']
 assert all(b[k]==r[k] for k in ['n','swaps','net','lost','mixed_fixed','pure_fixed','neutral'])
 n+=1
print(n,'matched H70')
print(d['oof','gate','Q','Q','A','train5'])
with open('key_results.csv','w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader()
 for r in rows:
  if r['group']=='gate' and r['part']!='all' and r['policy'] in ['train1','train5','train10','train20','p50','p60']:w.writerow(r)
if 'pack' in sys.argv:
 files=[p for p in sorted(Path('.').rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='SHA256.txt']
 sums={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 Path('SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
 out=Path.home()/'Downloads/H71_Offline_52.zip'
 with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for k in [*sums,'SHA256.txt']:z.write(k)
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in sums.items())
  print(out,len(z.namelist()),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
