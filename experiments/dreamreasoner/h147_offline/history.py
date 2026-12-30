"""H147 history extraction from native traces only. Keep aggregates per block, no answer text."""
import pandas as pd,numpy as np,zipfile,hashlib,gzip,orjson,json,os
from pathlib import Path
os.chdir(Path(__file__).parent)
H=Path('../h117_offline')
source=Path.home()/'Downloads/h115_full.zip'
with source.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
assert sha=='19d1dcd06a6bb414ff38f4c0b2d8ba9a824b097e1d34521cea77015874bf69d1'
hashes={source.name:sha}
def inp(name):
 f=H/'input'/name
 h=hashlib.sha256(f.read_bytes()).hexdigest()
 assert h+'  input/'+name in (H/'SHA256.txt').read_text(encoding='utf-8-sig').splitlines()
 hashes[name]=h
 return pd.read_csv(f,low_memory=False)
def save(d,k):d.to_csv(k,index=False,compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
a=inp('catalog.csv')
g=inp('gates.csv.gz')
b=inp('blocks.csv.gz')
e=inp('events.csv')
assert len(a)==1412 and len(g)==171953 and len(e)==127987
ax=g.merge(e[['tag','n','label','kind','bf_tie']],on=['tag','n','label'],how='left',validate='1:1')
assert len(ax)==len(g) and ax.kind.count()==len(e)
keep=['tag','uid','bench','quant','platform','training','primary','length','complete','src','grade_conflict','conditional','native','h17','delta','native_terminal','checks','gates','steps','sha256']
save(a[keep],'traces.csv')
save(ax,'gates.csv.gz')
Path('inputs.json').write_bytes(orjson.dumps(hashes,option=orjson.OPT_INDENT_2))
z=zipfile.ZipFile(source)
out=[]
for ix,r in enumerate(a.itertuples()):
 raw=z.read(('training/raw/' if r.training else 'source/')+r.tag+'.jsonl.gz')
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 rb=None
 for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
    x=orjson.loads(line)
    if isinstance(x,list):k,s,q,_,c,mask,t,p=x[:8]
    else:k,s,c,mask,t,p=(x[j] for j in ('block','step','chosen','hidden','tokens','probs'))
    if rb!=k:
        if rb is not None:out.append((r.tag,rb,N,nt,du,u,rev,exp,close,writes))
        rb=k;N=nt=du=rev=exp=close=writes=0;u=0.;last={}
    N+=1;nt+=len(c);high=max(p);du+=high<=.6;u+=1-high
    if len(mask)>1 and high-sorted(p)[-2]<=.02:close+=1
    cur=dict(zip(mask,t))
    if last:
        exp+=len(mask)
        rev+=sum(v!=last[j] for j,v in cur.items())
        writes+=sum(cur[j]!=last[j] for j in c)
    last=cur
 out.append((r.tag,rb,N,nt,du,u,rev,exp,close,writes))
 assert n==r.steps
 if ix%150==0:print(ix,len(out),flush=True)
d=pd.DataFrame(out,columns='tag block passes tokens low unc changes opportunities close writes'.split())
assert d[['tag','block','passes','tokens']].equals(b[['tag','block','passes','tokens']])
save(d,'blocks.csv.gz')
print('OK',len(d),d.passes.sum())
