"""Match one-shot actions to exact prefixes and later intervention-free suffixes."""
import numpy as np,pandas as pd,hashlib,sys,json
from pathlib import Path
from collections import defaultdict,Counter
O=Path('out/h180_offline')
def save(d,k):
    d.to_csv(O/(k+'.csv.gz'),index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
iv=pd.read_csv('out/h144_offline/inventory.csv').set_index('key')
iv=iv.join(pd.read_csv(O/'paths.csv').set_index('key')[['root','offset','last']])
assert len(iv)==3070 and iv.steps.sum()==9801219
iv[iv.offset.isna()].to_csv(O/'no_raw.csv')
iv=iv.dropna(subset=['offset']).copy()
iv[['offset','last']]=iv[['offset','last']].astype(int)
iv['end_ok']=(iv.complete==1)|(iv.output_length>=24576)
iv['direct']=iv.prompt_proof!='uid_only'
iv.to_csv(O/'inventory.csv')
a=pd.read_csv(O/'source_links.csv.gz',usecols='index key n src uid mode primary gate Y'.split())
x=pd.read_csv(O/'actions.csv.gz').rename(columns={'strict':'same_all'})
a=a[a.primary].merge(x,on=['key','n'],how='left',validate='1:1')
assert len(a)==663086 and (a.Y==2*(a.tb!=a.bb)+(a.q!=a.b)).all()
a['panel']='main'
d=pd.read_csv(O/'diagnostics.csv')
d=d[d.eligible & d.original & d.key.isin(iv.index)].copy()
d['panel']='diag';d['index']=-1-d.index
a=pd.concat([a,d[a.columns.intersection(d.columns)]],ignore_index=True)
assert (a['mode']==a.key.map(iv['mode'])).all()
a['platform']=a.key.map(iv.platform);a['direct']=a.key.map(iv.direct)
a['depth']=np.searchsorted([1024,4096,8192,16384],a.block,side='right')
a['kind']=np.select([a.q==a.b,(a.tq==a.qb)&(a.tb==a.bb)],['same','Pure'],'Mixed')
a['level']=np.where(a.q==a.b,1+(a.tq!=a.qb),2+(a.tq!=a.qb).astype(int)+(a.tb!=a.bb).astype(int))
a['addr']=a.key.map(iv.offset)+a.n-1
hist=np.memmap(O/'history.bin',mode='r',dtype='V32')
actual=np.memmap(O/'choice.bin',mode='r',dtype='<i4')
assert len(hist)==len(actual)==iv.steps.sum()
codes=np.stack([a.q+32*a.tq+1,a.b+32*a.tb+1,a.q+32*a.qb+1,a.b+32*a.bb+1],axis=1).astype(int)
assert ((np.diff(np.sort(codes),axis=1)!=0).sum(1)+1==a.level).all()
addr=a.addr.to_numpy()
assert ((actual[addr]<0)|(actual[addr]==codes[:,0])).all()
# Native runs can cover multiple requested points along the same uninterrupted history.
# Within each recorded trace, use the most recent prior nonnative step as segment start.
seg=np.empty(len(a),dtype=np.int64)
segments=[];beg=0
for k,ix in a.groupby('key').indices.items():
    r=iv.loc[k];off=r.offset;st=a.n.values[ix]-1
    changes=np.flatnonzero(actual[off:off+r.steps]<0)
    prior=np.searchsorted(changes,st)
    seg[ix]=beg+prior
    segments.extend([(k,int(n)+1) for n in np.r_[-1,changes]])
    beg+=len(changes)+1
a['seg']=seg
a['native_prefix']=np.array([n==0 for k,n in segments])[seg]
# Each candidate is keyed by a full pre-action history and the actually written token and position.
# The historical prefix includes q/t/p and the mask on every step, plus all previous writes.
wanted={u.tobytes() for u in hist[addr]}
donors={};bad=set();partial=set()
rank={}
for k,r in iv.iterrows():
    j=r.offset+max(0,r['last']-1);end=r.offset+r.steps
    ready=r.end_ok
    priority=(int(r.direct),int(r.complete),int(r.src=='H115'))
    for i in range(j,end):
        h=hist[i].tobytes()
        if h not in wanted:continue
        code=int(actual[i]);act=(h,code if code>=0 else -code-1)
        if not ready:
            partial.add(act);continue
        if act in donors and iv.at[donors[act],'out_sha']!=r.out_sha:bad.add(act)
        if act not in donors or priority>rank[act]:donors[act]=k;rank[act]=priority
for u in bad:donors.pop(u,None)
print('targeted prefixes',len(wanted),'donor actions',len(donors),'conflict',len(bad))
# Merge only within a trace for native continuation. Cross-trace reuse needs exact prefix evidence.
rows=[];cache={};jobs={};ids=np.empty_like(codes)
for i,(hh,cc) in enumerate(zip(hist[addr],codes)):
    h=hh.tobytes()
    for j,c in enumerate(cc):
        action=(h,int(c))
        if action not in cache:
            donor=donors.get(action,'')
            key=('ready',donor) if donor else (('native',int(seg[i])) if c==cc[0] and action not in bad else action)
            if key not in jobs:jobs[key]=len(jobs)
            idx=len(rows);cache[action]=idx
            rows.append((idx,i,j,int(c),jobs[key],donor,int(action in partial),int(action in bad)))
        ids[i,j]=cache[action]
u=pd.DataFrame(rows,columns=['action','row','arm','code','job','donor','partial','conflict'])
u['ready']=u.donor.ne('')
u['direct']=u.donor.map(iv.direct).eq(True)&a.direct.values[u.row]
u['mode']=a['mode'].values[u.row];u['uid']=a.uid.values[u.row]
u['platform']=a.platform.values[u.row]
u['n']=a.n.values[u.row];u['key']=a.key.values[u.row]
u['position']=(u.code-1)%32;u['token']=(u.code-1)//32
u['arm']=np.array(list('ABCD'))[u.arm]
for j,k in enumerate('ABCD'):a[k]=ids[:,j]
assert not u.groupby('job').uid.nunique().gt(1).any()
a['row']=np.arange(len(a))
save(a,'states');save(u,'actions_index')
print('main/diagnostic rows',a.panel.value_counts().to_dict())
print('covered actions',u.ready.sum(),'of',len(u),'missing jobs',u[~u.ready].job.nunique())
