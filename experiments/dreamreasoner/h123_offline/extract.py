from pathlib import Path
import orjson as js,hashlib,gzip,zipfile,sys,os,csv
import pandas as pd
os.chdir(Path(__file__).parent)
I=Path('input')
def sha(b):return hashlib.sha256(b).hexdigest()
def get(n,k):
 root=Path('../h%d_offline'%n)
 m={l[66:]:l[:64] for l in (root/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()}
 b=(root/k).read_bytes()
 assert sha(b)==m[k]
 (I/Path(k).name).write_bytes(b)
for k in ['results/branches.csv.gz','results/H94_cases.csv','input/sources.csv','input/arms.csv','input/blocks.jsonl.gz']:get(122,k)
iv=pd.read_csv(I/'sources.csv').set_index('key')
sys.path.insert(0,str(Path('../h104_offline').resolve()))
from reader import jobs,P
def iterator():
 seen=set()
 for name in ['H82','H35','H64','Legacy']:
  for src,ds,i,k,raw,_,_ in jobs(name):
   if k in iv.index and k not in seen and sha(raw)==iv.at[k,'trace_sha']:
    seen.add(k);yield k,raw
 for name in ['h82','h84']:
  z=zipfile.ZipFile('../h106_offline/'+name+'_extra.zip')
  for f in z.namelist():
   if f.endswith('/trace.jsonl.gz'):yield ('84@' if name=='h84' else '')+f.split('/')[0],z.read(f)
 for src,path,prefix in [('H94',P/'h94.zip','results/'),('H104','../h106_offline/h104_snapshot.zip','')]:
  z=zipfile.ZipFile(path)
  for k in iv[iv.src==src].index:yield k,z.read(prefix+k+'/trace.jsonl.gz')
def scan(key,uid,mode,platform,source,complete,length,raw,tag=None,teachers=None,fork=-1):
 ph=hashlib.sha256();out={};ed=[];rows=[]
 for n,l in enumerate(gzip.decompress(raw).splitlines(),1):
  a=js.loads(l)
  if type(a)==list:
   b,s,q,_,c,h,t,p=a[:8];w=None;bt,bp=(a[8:10] if len(a)>=10 else (None,None))
  else:
   b,s,q,c,h,t,p=[a[x] for x in ('block','step','q','chosen','hidden','tokens','probs')]
   w=a.get('written',a.get('committed_tokens'));bt=a.get('bf_tokens');bp=a.get('bf_probs')
  natural=[t[h.index(i)] for i in c]
  if w is None:w=natural
  sw=set(c)!=set(q);lock=w!=natural
  if len(q)==len(c)==1 and len(h)>1 and ((b>=32 and max(p)<=.60 and max(p)-sorted(p)[-2]<=.02) or sw or n==fork):
   x=q[0]
   if teachers is not None:
    g=teachers.pop(n)
    assert (b,s,h,t,p,x)==tuple(g[k] for k in ['block','step','hidden','tokens','probs','qpos'])
    bt,bp=g['bf_tokens'],g['bf_probs']
   st=sha(js.dumps([platform,uid,mode,ph.hexdigest(),b,s,h,t,p,q]))
   y=-1;gap=-1;kind='missing';strict=0
   if isinstance(bp,list) and isinstance(bt,list) and len(bp)==len(h)==len(bt):
    y=min(h,key=lambda j:(-bp[h.index(j)],j!=x,j));gap=max(bp)-sorted(bp)[-2]
    kind='tie' if gap==0 else 'same' if y==x else 'Pure' if all(t[h.index(i)]==bt[h.index(i)] for i in [x,y]) else 'Mixed'
    strict=int(kind=='Pure' and t==bt)
   rows.append([st,n,b,s,x,y,c[0],kind,strict,gap,len(ed),int(sw),max(p),max(p)-sorted(p)[-2],len(h),h,t])
  if sw or lock:ed.append(n)
  for i,v in zip(c,w):out[b+i]=(v,n)
  ph.update(js.dumps([b,s,q,c,h,t,p,w]))
 if teachers is not None:assert not teachers and not ed
 if tag is None:assert n==iv.at[key,'steps'] and ph.hexdigest()==iv.at[key,'path'],key
 for st,j,b,s,x,y,c,kind,strict,gap,prior,sw,conf,gapq,masks,h,t in rows:
  later=len(ed)-prior-sw
  # record all naturally revealed values on the competing positions
  v=[(i,t[m],*out.get(b+i,(-1,-1))) for m,i in enumerate(h)]
  wr.writerow([key,st,j,b,s,x,y,c,kind,strict,gap,prior,later,conf,gapq,masks,js.dumps(v).decode()])
 inv.writerow([key,uid,mode,platform,source,complete,length,sha(raw),ph.hexdigest(),n,len(rows),len(ed)])
with gzip.open(I/'gates.csv.gz','wt',newline='',compresslevel=2) as f,open(I/'traces.csv','w',newline='') as g:
 wr=csv.writer(f);inv=csv.writer(g)
 wr.writerow('key state n block step A bf chosen kind strict gap prior later conf gapq masks values'.split())
 inv.writerow('key uid mode platform src complete length sha path steps events edits'.split())
 with zipfile.ZipFile(P/'h115_full.zip') as z:
  m=js.loads(z.read('manifest.json'))
  def read(k):
   b=z.read(k);assert sha(b)==m[k];return b
  src=read('events.csv')
  assert sha(src)==sha(Path('../h116_offline/input/events.csv').read_bytes())
  plan=js.loads(read('plan.json'))['jobs']
  for i,(tag,r) in enumerate(plan.items(),1):
   raw=read('source/'+tag+'.jsonl.gz');assert sha(raw)==r['sha']
   u=[js.loads(l) for l in gzip.decompress(read('traces/'+tag+'.jsonl.gz')).splitlines()]
   assert [v['state'] for v in u]==r['checks']
   scan('115:'+tag,r['uid'],r['quant'],'H200','H115',r['complete'],r['length'],raw,tag,{v['n']:v for v in u})
   if i%150==0:print('H115',i)
 seen=set()
 for key,raw in iterator():
  r=iv.loc[key];assert key not in seen and sha(raw)==r.trace_sha
  scan(key,r.uid,r['quant'],r.platform,r.src,r.complete,r.length,raw,fork=r.fork)
  seen.add(key)
  if len(seen)%150==0:print('Legacy',len(seen))
 assert set(iv.index)==seen
print('OK',len(plan),len(seen))
