from common import *
base=D.parent/'h111_offline';sys.path.insert(0,str(base))
from reader import jobs,R
iv=get(src(111,'coverage.csv')).set_index('key')
iv=iv.loc[get(src(141,'edits_inventory.csv')).key]
def rawjobs():
 seen=set()
 for name in ['H82','H35','Legacy']:
  for source,ds,i,k,raw,_,_ in jobs(name):
   if k in iv.index and k not in seen and sha(raw)==iv.at[k,'trace_sha']:
    seen.add(k);yield k,raw
 z=zipfile.ZipFile('../h106_offline/h82_extra.zip')
 for f in z.namelist():
  if f.endswith('/trace.jsonl.gz'):yield f.split('/')[0],z.read(f)
 for typ,path,prefix in [('H94',P/'h94.zip','results/'),('H104','../h106_offline/h104_snapshot.zip','')]:
  z=zipfile.ZipFile(path)
  for k in iv[iv.src==typ].index:yield k,z.read(prefix+k+'/trace.jsonl.gz')
 for r in iv[iv.src=='H17'].itertuples():
  with zipfile.ZipFile(R/r.archive) as z:yield r.Index,z.read(r.member)
def parse(x):
 if type(x)==list:return x[0],x[1],x[4],x[5],x[6],x[7],None
 return x['block'],x['step'],x['chosen'],x['hidden'],x['tokens'],x['probs'],x.get('written',x.get('committed_tokens'))
part=sys.argv[1]
ledger={};don={};bad=set()
if part=='native':
 z=zipfile.ZipFile(P/'h115_full.zip')
 ix=get(src(150,'traces.csv'))
 for r in get(src(141,'native.csv.gz')).itertuples():
  if r.label>=2:ledger.setdefault(r.key,{})[r.n]=(r.state,r.A,r.b_pos,'Pure' if r.label==2 else 'Mixed')
 def gen():
  for r in ix.itertuples():
   yield r.tag,r.uid,r.quant,r.src,r.steps,r.sha256,z.read(('training/raw/' if r.training else 'source/')+r.tag+'.jsonl.gz')
else:
 for s in ['events','extra']:
  for k,a in lines(src(111,s+'.jsonl.gz')):
   for n,b,step,st,gate,q,c,bf in a:
    if bf and don.setdefault(st,bf)!=bf:bad.add(st)
 for st in bad:don.pop(st,None)
 for s in ['events','extra']:
  for k,a in lines(src(111,s+'.jsonl.gz')):
   if k not in iv.index:continue
   g={}
   for n,b,step,st,gate,q,c,bf in a:
    if st not in don or len(q)!=1:continue
    f,_,qf,bt,ba=don[st];x,old=q[0]
    if f!=x:g[n]=(st,x,f,'Pure' if (old,qf)==(ba,bt) else 'Mixed')
   ledger[k]=g
 def gen():
  for k,raw in rawjobs():
   r=iv.loc[k]
   yield k,r.uid,r.quant,r.src,r.steps,r.trace_sha,raw
counts=[]
with gzip.open(part+'.jsonl.gz','wb',compresslevel=1) as fo:
 for k,uid,quant,source,steps,hash0,raw in gen():
  assert sha(raw)==hash0
  checks=ledger.get(k,{})
  blocks=[];extra=[];missing=0
  last=None
  for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
   b,s,c,h,t,p,w=parse(js.loads(line))
   if last!=b:
    ids=[-1]*32;times=[0]*32
    blocks.append([b,ids,times]);last=b
   if n in checks:
    st,x,f,kind=checks[n]
    if c in [[x],[f]]:
     i=h.index(x);j=h.index(f)
     extra.append([n,b,s,st,kind,x,f,t[i],t[j],p[i],p[j],c[0],len(h)])
    else:missing+=1
   for j,pos in enumerate(c):
    assert times[pos]==0,(k,n,pos)
    ids[pos]=w[j] if w is not None else t[h.index(pos)]
    times[pos]=n
  assert n==steps and len(extra)+missing==len(checks)
  fo.write(js.dumps([k,uid,quant,source,blocks,extra])+b'\n')
  counts.append(dict(key=k,uid=uid,mode=quant,source=source,archive=part,steps=n,blocks=len(blocks),usable=len(extra),other=missing,sha=hash0))
  if len(counts)%200==0:print(part,len(counts),flush=True)
assert len(counts)==(1412 if part=='native' else 1333)
save(counts,part+'_catalog.csv')
Path(part+'_inputs.json').write_text(json.dumps(refs,indent=2))
print('OK',part,len(counts),sum(r['usable'] for r in counts))
