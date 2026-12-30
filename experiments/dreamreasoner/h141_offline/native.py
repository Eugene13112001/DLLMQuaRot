"""Native and independent training traces, no model calls. Aggregate to pass records."""
import zipfile,gzip,hashlib,orjson as js,os,csv,itertools
from pathlib import Path
from collections import defaultdict,Counter
import pandas as pd
D=Path(__file__).resolve().parent
os.chdir(D)
src=Path.home()/'Downloads/h115_full.zip'
with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='19d1dcd06a6bb414ff38f4c0b2d8ba9a824b097e1d34521cea77015874bf69d1'
z=zipfile.ZipFile(src)
cat=Path('../h117_offline/input/catalog.csv')
assert hashlib.sha256(cat.read_bytes()).hexdigest()=='3ccfc32d76581fe5bb2bc7a8ef198416ae1573215276bdfa4b747a633bb61a22'
iv=pd.read_csv(cat)
def lines(name):return map(js.loads,gzip.GzipFile(fileobj=z.open(name)))
refs={s:(t,p) for s,t,p,*_ in lines('training/references.jsonl.gz')}
tr=defaultdict(list)
for r in lines('training/events.jsonl.gz'):
 tr[r['key']].append(r)
def base(x):
 if type(x)==list:return x[0],x[1],x[2],x[4],x[5],x[6],x[7]
 return x['block'],x['step'],x['q'],x['chosen'],x['hidden'],x['tokens'],x['probs']
def follow(g,i,x,v):
 seen=[];future=[]
 for d in range(i,len(g)):
  b,s,q,c,h,t,p=g[d];j=h.index(x)
  seen.append(t[j]);future.append(p[j])
  if x in c:break
 assert x in c and len(seen)>=2 and seen[0]==v
 return [len(seen)-1,int(seen[1]!=v),int(any(y!=v for y in seen)),int(seen[-1]!=v),seen[-1],future[1],next((j for j,y in enumerate(seen) if y!=v),0)]
def old(g,i,x,v):
 if not i:return [-1,-1,-1]
 a=g[i-1];j=a[4].index(x)
 vals=[r[5][r[4].index(x)] for r in g[max(i-3,0):i]]
 return [int(a[5][j]!=v),a[6][j],sum(y!=v for y in vals)/len(vals)]
def scan(r):
 raw=z.read(('training/raw/' if r.training else 'source/')+r.tag+'.jsonl.gz')
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 data=tr[r.tag] if r.training else lines('traces/'+r.tag+'.jsonl.gz')
 checks={int(d['n']):d for d in data}
 assert len(checks)==r.gates
 if not checks:return
 n=0
 for bl,gr in itertools.groupby(map(js.loads,gzip.decompress(raw).splitlines()),lambda x:x[0] if type(x)==list else x['block']):
  g=list(gr)
  if not any(j in checks for j in range(n+1,n+1+len(g))):n+=len(g);continue
  g=list(map(base,g))
  for i,(b,s,q,c,h,t,p) in enumerate(g):
   n+=1
   if n not in checks:continue
   d=checks.pop(n)
   assert q==c==[int(d['qpos'])] and b==int(d['block']) and s==int(d['step'])
   if r.training:bt,bp=refs[d['state']]
   else:
    assert h==d['hidden'] and t==d['tokens'] and p==d['probs']
    bt,bp=d['bf_tokens'],d['bf_probs']
   a=h.index(q[0]);f=h.index(int(float(d['bfpos'])))
   assert p[a]==max(p) and bp[f]==max(bp)
   rank=sorted((j for j in range(len(h)) if j!=a),key=lambda j:(-p[j],h[j]))
   j=f if f!=a else rank[0]
   lab=2*int(f!=a)+int(t[a]!=bt[a] or t[f]!=bt[f])
   assert lab==int(float(d['label']))
   other=min([k for k in rank if k!=j],key=lambda k:(abs(p[k]-p[j]),h[k]),default=None)
   def record(v):
    x=h[v]
    return [x,t[v],bt[v],p[v],bp[v],rank.index(v)+2,*old(g,i,x,t[v]),*follow(g,i,x,t[v])]
   yield [r.tag,r.uid,r.quant,r.src if r.training else 'H115' if r.primary else 'alternate',int(r.complete),n,b,s,len(h),lab,int(t==bt),d['state'],h[a],t[a],bt[a],p[a],bp[a],p[a]-p[rank[0]],int(bp.count(max(bp))>1),int(p.count(max(p))>1),*old(g,i,h[a],t[a]),*record(j),*(record(other) if other is not None else ['']*16)]
 assert not checks
head='key uid mode src complete n block step masks label strict state A a0 abf pa ba gap bftie qtie oldA prevA histA'.split()
for k in ['b','c']:head+=[k+'_'+v for v in 'pos tok teacher p bp rank prior prev hist wait immediate ever changed final p1 first'.split()]
count=0
with gzip.open('native.csv.gz','wt',newline='',compresslevel=1) as out:
 w=csv.writer(out);w.writerow(head)
 for j,r in enumerate(iv.itertuples(),1):
  for row in scan(r):assert len(row)==len(head);w.writerow(row);count+=1
  if j%100==0:print(j,count,flush=True)
assert count==171953
iv[['tag','uid','quant','src','training','primary','complete','gates','sha256']].to_csv('native_inventory.csv',index=False)
print('Verified',len(iv),count)
