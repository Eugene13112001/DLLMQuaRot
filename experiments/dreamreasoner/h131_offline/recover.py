"""Recover local two-sided labels from strict logged histories before budgeting new branches."""
from pathlib import Path
import pandas as pd,numpy as np,zipfile,io,gzip,hashlib,orjson as js,sys
D=Path(__file__).resolve().parent
P=Path.home()/'Downloads'
sys.path.insert(0,str(Path('out/h104_offline').resolve()))
from reader import jobs,Z
def sha(x):return hashlib.sha256(x).hexdigest()
d=pd.read_csv(D/'candidates.csv.gz')
prev=pd.read_csv(D/'previous.csv')
g=pd.read_csv(D/'matches.csv.gz')
tr=pd.read_csv('out/h123_offline/input/traces.csv').set_index('key')
h82=zipfile.ZipFile(Z);h115=zipfile.ZipFile(P/'h115_full.zip');h94=zipfile.ZipFile(P/'h94.zip')
h123=zipfile.ZipFile(P/'h123a.zip')
ex={}
def row(v):
    a=js.loads(v)
    if type(a)==list:return tuple(a[i] for i in [0,1,2,4,5,6,7])+(None,)
    return tuple(a[k] for k in ('block','step','q','chosen','hidden','tokens','probs'))+(a.get('written',a.get('committed_tokens')),)
def extra():
    hashes=set(d.loc[(d.src=='H82')&(~d.historical),'exact'])
    add=[]
    for r in pd.read_csv(io.BytesIO(h123.read('per_id.csv'))).query("kind=='generated'").itertuples():
        k='123a:'+r.fid+'_A';raw=h123.read('results/'+r.fid+'_A/trace.jsonl.gz')
        assert sha(raw)==r.trace_sha
        ex[k]=raw
        path=hashlib.sha256()
        for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
            b,s,q,c,h,t,p,w=row(line)
            if w is None:w=[t[h.index(i)] for i in c]
            if len(q)==len(c)==1 and len(h)>1:
                st=sha(js.dumps(['H200',r.uid,'Q' if r.mode.startswith('qumix') else 'K',path.hexdigest(),b,s,h,t,p,q]))
                if st in hashes:add.append(dict(key=k,state=st,n=n,chosen=c[0],source='H123A',complete=1))
            path.update(js.dumps([b,s,q,c,h,t,p,w]))
    return pd.DataFrame(add)
g=pd.concat([g,extra()],ignore_index=True)
g=g.merge(d.loc[(d.src=='H82')&~d.historical,['exact','chosen','A','B','key','n']],left_on='state',right_on='exact',suffixes=['','_obs'])
g['side']=np.where(g.chosen==g.A,'A',np.where(g.chosen==g.B,'B','other'))
g=g[(g.side!=g.chosen_obs)&(g.side!='other')].sort_values(['complete','key'],ascending=[False,True])
needed=set(g.loc[g.source.isin(['H31','Native','Rank']),'key'])
if needed:
    for _,_,_,k,raw,_,_ in jobs('Legacy'):
        if k in needed and sha(raw)==tr.at[k,'sha']:ex[k]=raw
print('Other side hits',len(g),g.groupby('source').size(),flush=True)
def get(k):
    if k in ex:return ex[k]
    src=tr.at[k,'src']
    if src=='H115':raw=h115.read('source/'+k[4:]+'.jsonl.gz')
    elif src=='H94':raw=h94.read('results/'+k+'/trace.jsonl.gz')
    elif src=='H82':raw=h82.read('dream_h82a_fullbf_order_4layers_24576_v1/results/'+k+'/trace.jsonl.gz')
    elif src=='H35':raw=(next(P.glob('dream_h35_bf*'))/(k+'.jsonl.gz')).read_bytes()
    else:raise KeyError(k)
    assert sha(raw)==tr.at[k,'sha']
    return raw
from functools import lru_cache
@lru_cache(12)
def lines(k):return gzip.decompress(get(k)).splitlines()
def extract(k,n):
    arr=lines(k)
    if len(arr)<=n:return None
    b,s,q,c,h,t,p,w=row(arr[n-1])
    i=c[0]
    if w is not None and w!=[t[h.index(i)]]:return None
    bl,ss,_,_,hh,tt,pp,_=row(arr[n])
    if bl!=b or ss!=s+1 or sorted(hh)!=sorted(set(h)-{i}):return None
    return (b,s,h,t,p,q),i,(hh,tt,pp)
def loss(a,j):
    (_,_,h,t,p,_),_,(hh,tt,pp)=a
    j0=h.index(j);j1=hh.index(j)
    u=p[j0];v=pp[j1];change=t[j0]!=tt[j1]
    return (u-min(v,1-v),u) if change else (u-v,u-v)
out=[];bad=0;states=set()
for r in g.itertuples():
    if r.chosen_obs=='other':continue
    a=extract(r.key,r.n);b=extract(r.key_obs,r.n_obs)
    if not a or not b:bad+=1;continue
    if r.side=='B':a,b=b,a
    assert a[0]==b[0] and (a[1],b[1])==(r.A,r.B)
    lo1,hi1=loss(b,r.A);lo2,hi2=loss(a,r.B)
    bound=int(lo2-hi1>1e-10)-int(hi2-lo1< -1e-10)
    out.append(dict(exact=r.exact,other_key=r.key,other_n=r.n,other_side=r.side,complete_alt=r.complete,source=r.source,
        lossA_low=lo1,lossA_high=hi1,lossB_low=lo2,lossB_high=hi2,bound=bound))
u=pd.DataFrame(out)
assert u.groupby('exact').bound.nunique().max()==1
u=u.drop_duplicates('exact').merge(d[['exact','state','key','n','uid','mode','kind','A','B','historical','block','step']],on='exact',validate='1:1')
assert not u.historical.any() and set(u.state).isdisjoint(prev[prev.top2].state)
u.to_csv(D/'recovered.csv',index=False)
print('excluded missing next step or forced',bad)
print(u.groupby(['mode','kind','complete_alt']).bound.agg(['size',lambda x:(x!=0).sum()]))
print(u.groupby('source').size())
