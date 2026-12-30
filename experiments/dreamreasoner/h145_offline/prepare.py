"""Build the decision-time panel from archived trajectories. No answer features."""
from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,gzip,orjson as js,itertools
D=Path(__file__).resolve().parent
def read(n,path):
 f=D.parent/('h%d_offline'%n)/path
 sha=hashlib.sha256(f.read_bytes()).hexdigest()
 assert sha+'  '+path in (f.parent if '/' not in path else f.parent.parent).joinpath('SHA256.txt').read_text().splitlines()
 sources[str(n)+'/'+path]=sha
 return pd.read_csv(f,low_memory=False)
def save(x,k):
 pd.DataFrame(x).to_csv(D/k,index=False,compression={'method':'gzip','mtime':0} if k.endswith('gz') else None,float_format='%.12g')
sources={}
a=read(119,'results/traces.csv')
h=read(119,'input/h117_h17_checks.csv.gz').sort_values(['key','pass_id'])
iv=read(144,'inventory.csv')
assert a.key.is_unique and not a.duplicated(['uid','mode']).any() and len(a)==1714
assert np.allclose(a.delta,a.h17-a.native,equal_nan=True)
assert len(h)==139632 and (h.swap==((h.old!=h.local)&(h.margin>=.01))).all()
first=h[h.swap==1].drop_duplicates('key').set_index('key')
h=h[h.pass_id<=h.key.map(first.pass_id)]
fields=['pass_id','block','step','old','new','old_id','new_id','top','hidden','gap','margin']
hh={k:list(g.itertuples()) for k,g in h.groupby('key')}
df=a[['uid','key','mode','bench','tag','native','h17','delta','result','grade','clean','strict','conditional','swaps','alignment','bf_len']].copy()
df=df.merge(first[fields],left_on='key',right_index=True,how='left',validate='1:1')
assert (df.pass_id.notna()==df.swaps.gt(0)).all()
X=[];mapping={}
for r in df[df.swaps>0].itertuples():
 g=hh[r.key];prev=g[:-1];b=int(r.block);nb=(b+31)//32
 assert r.pass_id>=r.step and r.block>=32 and g[-1].swap==1
 dt=dict(key=r.key,depth=np.log1p(b),nb=nb,dist=abs(r.new-r.old),hist_steps=r.pass_id-1,
    gate_rate=100*len(prev)/(r.pass_id-1),gate_max=max(pd.Series([z.block for z in prev],dtype=float).value_counts(),default=0),
    gate_recent=sum(z.block>=b-128 for z in prev)/min(nb+1,5),gate_prior=len(prev),
    proposal_prior=sum(z.local!=z.old for z in prev),passes32=32*(r.pass_id-r.step)/b)
 assert 0<dt['passes32']<=32
 X.append(dt);mapping[r.uid,r.mode]=r.key
df=df.merge(pd.DataFrame(X),on='key',how='left')
sys.path.insert(0,str(D.parent/'h144_offline'))
from inventory import rawstream,unpack
def scan(raw,g):
 end=g[-1].pass_id
 hist=[];cur=None;idx=0;digest=hashlib.sha256()
 for n,line in enumerate(gzip.decompress(raw).splitlines(),1):
    b,s,q,c,mask,t,p,w,_,_=unpack(js.loads(line))
    if cur!=b:
        cur=b;prev={};top=None;rec=[];hist.append((b,rec))
    high=max(p)
    if b>=32 and len(q)==1 and len(mask)>1 and high<=.60 and high-sorted(p)[-2]<=.02:
        if idx>=len(g):return 'extra_gate',None
        z=g[idx];idx+=1
        if (n,b,s,len(mask),q[0]+b,t[mask.index(q[0])])!=(z.pass_id,z.block,z.step,z.hidden,z.old,z.old_id):return 'gate',None
        if not (abs(high-z.top)<1e-6 and abs(high-sorted(p)[-2]-z.gap)<1e-6):return 'prob',None
    if n==end:
        if idx!=len(g) or b!=g[-1].block or s!=g[-1].step:return 'target',None
        if z.new-b not in mask or t[mask.index(z.new-b)]!=z.new_id:return 'alternative',None
        digest.update(js.dumps([b,s,q,mask,t,p]))
        break
    if q!=c or [t[mask.index(i)] for i in c]!=w:return 'earlier_edit',None
    digest.update(js.dumps([b,s,q,mask,t,p,c,w]))
    ranks=sorted(range(len(mask)),key=lambda i:(-p[i],mask[i]))
    leader=mask[ranks[0]]
    close=int(len(p)>1 and high-p[ranks[1]]<=.02)
    ch=sum(i in prev and prev[i]!=v for i,v in zip(mask,t))
    den=sum(i in prev for i in mask)
    rec.append([1-high,1-sum(p)/len(p),ch,den,close,len(c),sum(i in prev and prev[i]!=t[mask.index(i)] for i in c),int(high<=.6),int(den>0 and ch>0)])
    prev=dict(zip(mask,t))
 else:return 'short',None
 blocks=[]
 for b,l in hist[:-1]:
    u,v,ch,den,close,nt,w,lo,flag=np.sum(l,axis=0)
    assert nt==32+min(b,0)
    blocks.append([b,len(l),nt,u,v,ch,den,close,w,lo,flag])
 return 'ok',(blocks,digest.hexdigest())
def feats(key,blocks):
 A=np.asarray(blocks)
 assert len(A)>0
 for win in [0,4,16,64]:
    a=A[-win:]
    b,n,t,u,v,ch,den,c,w,lo,flag=a.sum(0)
    rates=a[:,5]/np.maximum(a[:,6],1)
    yield dict(key=key,window=win,blocks=len(a),tokens=t,passes=n,unc=u/n,all_unc=v/n,
        revision=ch/max(den,1),changed_pass=flag/n,close=c/n,slow=32*n/t,write_change=w/t,
        low=lo/n,peak=rates.max(),spread=rates.std(),burst=(a[:,7]/a[:,1]).max(),
        trend=rates[-1]-rates[:-1].mean() if len(a)>1 else np.nan)
priorities=['H115','H35','Native','H82','H94','H123A','H31','Rank']
iv['target']=[mapping.get((u,m)) for u,m in zip(iv.uid,iv['mode'])]
wanted=iv[iv.target.notna()&iv.src.isin(priorities)&(iv.platform=='H200')].set_index('key')
rawrows=[];found={};alternates=[]
for j,(k,raw) in enumerate(rawstream(set(wanted.index))):
 r=wanted.loc[k]
 assert hashlib.sha256(raw).hexdigest()==r.sha
 status,values=scan(raw,hh[r.target])
 rawrows.append(dict(source_key=k,key=r.target,src=r.src,sha=r.sha,status=status,signature=values[1] if values else ''))
 if values:
    rank=(priorities.index(r.src),int(k!='115:'+str(df.set_index('key').at[r.target,'tag'])) if r.src=='H115' else 0,k)
    if r.target not in found or rank<found[r.target][0]:found[r.target]=(rank,values[0],r.src,k)
 if j%300==0:print(j,len(found),flush=True)
rr=pd.DataFrame(rawrows);save(rr,'sources_audit.csv.gz')
assert set(rr.source_key)==set(wanted.index)
print(pd.crosstab(rr.src,rr.status))
nuniq=rr[rr.status=='ok'].groupby('key').signature.nunique()
print('Multiple histories',sum(nuniq>1))
windows=[];bl=[]
for key,(_,blocks,src,k) in found.items():
 for v in feats(key,blocks):windows.append(dict(**v,src=src,source_key=k,consistent=nuniq[key]==1))
 for row in blocks:bl.append([key,*row])
w=pd.DataFrame(windows);save(w,'windows.csv.gz')
save(pd.DataFrame(bl,columns='key block passes tokens unc_sum all_unc_sum changes exposures close changed_writes low changed_pass'.split()),'blocks.csv.gz')
df=df.merge(w[w.window==0],on='key',how='left',validate='1:1')
assert np.allclose(df.dropna(subset=['passes']).passes32,df.dropna(subset=['passes']).slow)
print(pd.crosstab(df['mode'],df.src.fillna('none')))
e=read(140,'events.csv.gz')
e=e[(e.src=='H82') & e.prefix].sort_values(['key','n']).copy()
e['target']=[mapping.get((u,m)) for u,m in zip(e.uid,e['mode'])]
e=e[e.target.notna()].copy()
e['stop']=e.target.map(first.pass_id)
assert (e.n<=e.stop).all()
L=[8,17,26,35]
hidden=[]
for key,y in e.groupby('target'):
 g=y[y.n<y.stop]
 rec=dict(key=key,h_pre=len(g),h_here=int(y.edit.any()),h_key=y.key.iloc[0])
 for l in L:
    z=g['norm'+str(l)]
    if len(z):
        rec['avg'+str(l)]=z.mean()
        rec['last'+str(l)]=z.iloc[-1]
        if len(z)>1:rec['drift'+str(l)]=z.iloc[-1]-z.iloc[0]
    if y.edit.any():rec['here'+str(l)]=y.loc[y.edit,'norm'+str(l)].iloc[0]
 hidden.append(rec)
df=df.merge(pd.DataFrame(hidden),on='key',how='left',validate='1:1')
save(e[['target','key','n','block','step','edit','stop']+['norm'+str(l) for l in L]],'hidden_prefix.csv.gz')
df['eligible']=df.clean & df.swaps.gt(0)
df['raw_ok']=df.eligible & df.consistent.eq(True)
save(df,'panel.csv.gz')
save(df.groupby(['bench','mode','result'],dropna=False).agg(n=('key','size'),graded=('grade','sum'),clean=('clean','sum'),eligible=('eligible','sum'),raw=('raw_ok','sum'),hidden=('avg35','count')).reset_index(),'coverage.csv')
(D/'inputs.json').write_bytes(js.dumps(sources,option=js.OPT_INDENT_2))
print(df[df.eligible].groupby('mode')[['raw_ok','avg35','drift35','here35']].count())
print(df[df.raw_ok].groupby('mode').result.value_counts())
