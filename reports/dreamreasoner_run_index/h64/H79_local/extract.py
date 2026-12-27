import csv,json,hashlib,zipfile,io,gzip,sys,math,statistics
from pathlib import Path
from collections import Counter
p=Path.home()/'Downloads';H=next(p.glob('dream_h64_pilot*'),None)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(f,r):
 with open(f+'.csv','w',newline='') as g:
  w=csv.DictWriter(g,r[0]);w.writeheader();w.writerows(r)
def jobs():
 z=zipfile.ZipFile(p/'h35.zip')
 assert sha((p/'h35.zip').read_bytes())=='0694b473b1c8b857f25a4367cb5aa12ffe1a3fc397fae9aa949e6df86f9f6253'
 for j in json.loads(z.read('plan.json')):
  k=j['key'];blob=z.read(k+'.jsonl.gz');assert sha(blob)==json.loads(z.read(k+'.json'))['trace_sha']
  yield 'H35',k,j['ds']+str(j['id']),j['ds'],blob,j
 for r in json.loads((H/'index.json').read_bytes()):
  j=r['job'];k=j['key'];d=H/k;blob=(d/'trace.jsonl.gz').read_bytes();assert sha(blob)==r['sha']['trace.jsonl.gz']
  yield 'H64',k,j['uid'],j['ds'],blob,dict(length=json.loads((d/'result.json').read_bytes())['length'],passes=r['passes'])
 for root in sorted(p.glob('dream_aime*')):
  for f in sorted(root.glob('*.jsonl.gz')):
   k=f.name.split('.')[0];j=f.with_name(k+'.json')
   v=json.loads(j.read_bytes()) if j.exists() else {}
   yield ('BF16' if 'bf16' in k else 'Rank' if 'bf_rank' in k else 'Native'),k,'aime'+k.split('_')[0],'aime',f.read_bytes(),dict(length=v.get('length',len(v.get('token_ids',[]))))
 for f in sorted(Path('../../h28/rawtest').glob('*.jsonl.gz')):
  if 'h17' not in f.name:yield 'OmniNative',f.name.split('.')[0],'omni'+f.name.split('_')[0],'omni',f.read_bytes(),{}
 z=zipfile.ZipFile(next(p.glob('DreamReasoner_H01*/DreamReasoner_data.zip')))
 a=zipfile.ZipFile(io.BytesIO(z.read('Downloads/h31.zip')))
 for n in a.namelist():
  if n.endswith('jsonl.gz'):
   ds,id=n.split('/')[-1].split('_')[:2];yield 'H31',n.split('.')[0],ds+id,ds,a.read(n),{}

