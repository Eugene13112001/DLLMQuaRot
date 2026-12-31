"""Read the actual quantized trace for 8 blocks around each recorded fork."""
import hashlib,sys,os,gzip,math,zipfile
from pathlib import Path
import orjson as js
import numpy as np,pandas as pd
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path.cwd()/'out'
O=root/'h177_future'
O.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'h144_offline'))
import inventory as v
base=root/'h176_after'
d=pd.read_csv(base/'pairs.csv.gz',dtype={'key':str})
c=pd.read_csv(base/'traces.csv.gz')
c['tag']=np.where(c.archive.eq('native'),'115:'+c.key,c.key)
assert all(v.iv[r.tag]['sha']==r.sha for r in c.itertuples())
lookup=c.set_index('tag').key.to_dict()
a=pd.read_csv(root/'h123a_analysis/forks.csv')
f=d[(d.source=='H94')&(d.design=='order')].merge(a[['fid','B-A']],on='fid',validate='1:1')
assert len(f)==37 and (f['B-A']==f.delta).all()
extra=pd.read_csv(v.z123.open('per_id.csv'))
for r in extra.itertuples():
    k='123a:'+r.fid+'_'+r.arm
    assert v.iv[k]['sha']==r.trace_sha
    lookup[k]=k
want={k:set() for k in lookup.values()}
def request(k,b):
    want[k].update(range(b-32*8,b+32*9,32))
for r in d.itertuples():
    for k in [r.Akey,r.Bkey]:request(k,r.bl)
for r in f.itertuples():
    for s in 'ABCE':request('123a:'+r.fid+'_'+s,r.bl)
seen=set();rows=[];files=[];rev=[]
def stream():
    import io
    available={k for k in lookup if v.iv[k]['src'] not in ['H31','Rank']}
    yield from v.rawstream(available)
    outer=zipfile.ZipFile(next(v.P.glob('DreamReasoner_H01*/DreamReasoner_data.zip')))
    z=zipfile.ZipFile(io.BytesIO(outer.read('Downloads/h31.zip')))
    for k in lookup:
        if v.iv[k]['src']=='H31':yield k,z.read(k+'.jsonl.gz')
        if v.iv[k]['src']=='Rank':
            for f in v.P.glob('dream_aime90*/'+k+'.jsonl.gz'):yield k,f.read_bytes()
for tag,raw in stream():
    assert tag not in seen and v.iv[tag]['sha']==v.sha(raw)
    seen.add(tag)
    k=lookup[tag]
    fields=set();ct=0;last=None
    for n,z in enumerate(v.lines(raw),1):
        block=z[0] if type(z)==list else z['block']
        if block not in want[k]:continue
        b,s,q,chosen,h,t,p,w,bt,bp=v.unpack(z)
        if last is not None and last[0]==b and last[1]+1==s:
            prev=last[2]
            assert all(i in prev for i in h)
            rev.append((k,b,s,len(h),sum(prev[i]!=val for i,val in zip(h,t))))
        last=(b,s,dict(zip(h,t)))
        if isinstance(z,dict):fields.update(z)
        if len(h)<2 or len(q)!=1:continue
        i=h.index(q[0]);y=sorted(p,reverse=True)
        if p[i]!=y[0]:continue
        g=y[0]-y[1]
        m=np.nan
        if isinstance(z,dict) and z.get('top2_probs'):
            u,l=z['top2_probs'][i][:2]
            if z['top2_ids'][i][0]==t[i]:m=math.log(u/max(l,1e-30))
        bf=np.nan
        if isinstance(bp,list) and len(bp)==len(h):
            bb=sorted(bp,reverse=True);bf=bb[0]-bb[1]
        rows.append((k,n,b,s,len(h),q[0],y[0],g,float(g<=.02),m,bf,int(q!=chosen),int(y[0]<=.60 and b>=32 and g<=.02)))
        ct+=1
    files.append((tag,k,v.sha(raw),n,ct,','.join(sorted(fields))))
    if len(seen)%250==0:print(len(seen),len(rows),flush=True)
missing=set(lookup)-seen
assert all(v.iv[k]['src']=='Rank' for k in missing)
pd.DataFrame(sorted(missing),columns=['missing_raw_key']).to_csv(O/'missing.csv',index=False)
pd.DataFrame(rev,columns=['key','block','step','tested','revised']).to_csv(O/'revisions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
x=pd.DataFrame(rows,columns='key n block step masks qpos max gap close margin bf_gap changed gate'.split())
assert not x.duplicated(['key','n']).any()
print('read',len(seen),x.count().to_dict())
x.to_csv(O/'margins.csv.gz',index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
pd.DataFrame(files,columns='tag key sha steps used fields'.split()).to_csv(O/'inventory.csv',index=False)
