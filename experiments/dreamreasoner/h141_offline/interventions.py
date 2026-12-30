"""Reconstruct committed values at all one-position order edits, H111 ledger."""
from pathlib import Path
import orjson as js,pandas as pd,os,sys,hashlib,gzip,csv,zipfile,itertools
D=Path(__file__).resolve().parent
os.chdir(D)
base=D.parent/'h111_offline';sys.path.insert(0,str(base))
from reader import jobs,sha,P,R
def file(k):
 f=base/k
 assert sha(f.read_bytes())==dict((s[66:],s[:64]) for s in (base/'SHA256.txt').read_text('utf8').splitlines())[k]
 return f
iv=pd.read_csv(file('coverage.csv')).set_index('key')
sources=['H82','H35','H17','H31','H94','H104','Rank']
def rawjobs():
 seen=set()
 for name in ['H82','H35','Legacy']:
  for src,ds,i,k,raw,_,_ in jobs(name):
   if k in iv.index and k not in seen and iv.at[k,'src'] in sources and sha(raw)==iv.at[k,'trace_sha']:
    seen.add(k);yield k,raw
 z=zipfile.ZipFile('../h106_offline/h82_extra.zip')
 for f in z.namelist():
  if f.endswith('/trace.jsonl.gz'):yield f.split('/')[0],z.read(f)
 for src,path,prefix in [('H94',P/'h94.zip','results/'),('H104','../h106_offline/h104_snapshot.zip','')]:
  z=zipfile.ZipFile(path)
  for k in iv[iv.src==src].index:yield k,z.read(prefix+k+'/trace.jsonl.gz')
 for r in iv[iv.src=='H17'].itertuples():
  with zipfile.ZipFile(R/r.archive) as z:yield r.Index,z.read(r.member)
donors={};bad=set();ed={}
for s in ('events','extra'):
 for k,events in map(js.loads,gzip.open(file(s+'.jsonl.gz'))):
  edits={}
  for n,b,step,st,gate,q,c,bf in events:
   if bf:
    if donors.setdefault(st,bf)!=bf:bad.add(st)
   if q!=c:edits[n]=(b,step,st,gate,q,c,bf)
  ed[k]=edits
for st in bad:donors.pop(st,None)
def parse(line):
 a=js.loads(line)
 if isinstance(a,list):b,s,q,_,c,h,t,p=a[:8];w=None
 else:
  b,s,q,c,h,t,p=(a[k] for k in ('block','step','q','chosen','hidden','tokens','probs'))
  w=a.get('written',a.get('committed_tokens'))
 return b,s,q,c,h,t,p,w
def scan(k,raw,r):
 assert sha(raw)==r.trace_sha
 e=ed[k];n=0
 if not e:return
 for b,g in itertools.groupby(map(parse,gzip.decompress(raw).splitlines()),lambda x:x[0]):
  v=list(g)
  for j,(_,s,q,c,h,t,p,w) in enumerate(v):
   n+=1
   if n not in e:continue
   b0,s0,st,gate,nat,act,bf=e[n]
   assert b0==b and s==s0
   rec=dict(key=k,uid=r.uid,mode=r.quant,src=r.src,n=n,block=b,step=s,gate=int(gate),state=st,kind='unknown',status='other_edit')
   if len(nat)!=1 or len(act)!=1 or nat[0][0]==act[0][0]:
    yield rec;continue
   x,old=nat[0];y,val=act[0];i=h.index(x);ii=h.index(y)
   assert t[i]==old
   rec.update(A=x,B=y,old=old,other=val,forced_now=int(val!=t[ii]),pa=p[i],pb=p[ii],gap=p[i]-p[ii],masks=len(h),
    adjacent=int(abs(x-y)==1),distance=abs(x-y),same=int(old==val),rank=1+sum(y0>p[ii] for y0 in p),
    oldA=int(v[j-1][5][v[j-1][4].index(x)]!=old) if j else -1,source_bf='none')
   teacher=donors.get(st)
   if teacher:
    f,margin,qf,bt,ba=teacher
    assert qf==t[h.index(f)]
    kind=('Pure' if (old,qf)==(ba,bt) else 'Mixed') if f!=x else ('clean' if ba==old else 'token_only')
    rec.update(kind=kind,bfpos=f,bfmargin=margin,teacherA=ba,teacherB=bt,restore=int(y==f),source_bf='direct' if bf else 'matched')
   hist=[];extra=0;rec['status']='censored'
   for m in range(j+1,len(v)):
    _,_,q2,c2,h2,t2,p2,w2=v[m]
    if x not in h2:break
    z=h2.index(x);hist.append(t2[z])
    if len(hist)==1:
     common=[u for u in h2 if u!=x and u in h]
     rec.update(p1=p2[z],peer_count=len(common),peers=sum(t[h.index(u)]!=t2[h2.index(u)] for u in common))
    if x in c2:
     actual=t2[z] if w2 is None else w2[c2.index(x)]
     rec.update(status='ok',wait=len(hist),immediate=int(hist[0]!=old),ever=int(any(a!=old for a in hist)),changed=int(actual!=old),final=actual,
       forced=int(t2[z]!=actual),another=extra,first=next((dt for dt,u in enumerate(hist,1) if u!=old),0))
     break
    extra+=int(set(q2)!=set(c2))
   yield rec
 assert n==r.steps
cols='key uid mode src n block step gate state kind status A B old other forced_now pa pb gap masks adjacent distance same rank oldA source_bf bfpos bfmargin teacherA teacherB restore p1 peer_count peers wait immediate ever changed final forced another first'.split()
counts=[]
with gzip.open('edits.csv.gz','wt',newline='',compresslevel=1) as out:
 w=csv.DictWriter(out,fieldnames=cols);w.writeheader()
 for k,raw in rawjobs():
  r=iv.loc[k]
  rows=list(scan(k,raw,r));assert len(rows)==len(ed[k])==r.edits
  w.writerows(rows);counts.append((k,len(rows)))
  if len(counts)%100==0:print(len(counts),k,flush=True)
d=iv[iv.src.isin(sources)]
assert set(d.index)==set(k for k,n in counts) and len(d)==len(counts)
d[['uid','quant','src','steps','gates','edits','trace_sha']].to_csv('edits_inventory.csv')
print('OK',len(counts),sum(n for k,n in counts),'bad teachers',len(bad))
