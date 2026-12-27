import hashlib,json,csv,sys
from pathlib import Path
H=Path.home()/'Downloads/dream_h64_pilot100_4x32_24576_v1'
O=Path(__file__).resolve().parent/'H68_local'
O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
idx=read(H/'index.json')
if __name__=='__main__':
 sig=sha(H/'protocol.json');pr=read(H/'protocol.json')
 assert sig=='c07d1aadf80f4d314b865d89a5b78a33d8405ef2ed49c9c9c596f445b9adab26'
 for k,name in [('plan','plan.json'),('script','collector.py'),('engine','engine64.py')]:print(name,sha(H/name)==pr[k])
 print('index',len(idx),'dirs',len(list(H.glob('*/meta.json'))),'free check')
 missing=[];errors=[]
 with (O/'integrity.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['key','file','size','expected_sha','actual_sha','ok'])
  for m in idx:
   k=m['job']['key'];d=H/k
   if read(d/'meta.json')!=m or m['protocol']!=sig:errors.append(k)
   for name,digest in m['sha'].items():
    assert name in ['hidden.bf16','trace.jsonl.gz','result.json']
    p=d/name;n=p.stat().st_size if p.exists() else -1
    if name=='hidden.bf16' and n!=m['checks']*256*m['width']:
     missing.append((k,m['checks']*256*m['width']-n));actual=''
    else:actual=sha(p) if n>=0 else ''
    if digest!=actual:errors.append((k,name))
    w.writerow([k,name,n,digest,actual,digest==actual])
 print('missing',missing,'errors',errors,'states',sum(m['checks'] for m in idx))
 sys.exit(bool(errors))
