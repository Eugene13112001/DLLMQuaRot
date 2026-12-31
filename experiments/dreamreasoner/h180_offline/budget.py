"""Budget without grades, including pre-specified matched and paired feasibility panels."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
O=Path('out/h180_offline')
a=pd.read_csv(O/'states.csv.gz',low_memory=False)
u=pd.read_csv(O/'actions_index.csv.gz',low_memory=False)
assert np.array_equal(u.action,u.index)
arms=list('ABCD')
counts=[];detail=[]
def stats(scope,d):
    for mode,t in [('all',d),*d.groupby('mode')]:
        ar=t[arms].to_numpy().astype(int)
        idx=np.unique(ar)
        w=u.iloc[idx]
        ready=u.ready.values[ar]
        q=w[~w.ready]
        counts.append(dict(scope=scope,mode=mode,states=len(t),tasks=t.uid.nunique(),slots=ar.size,
            covered=ready.sum(),all_ready=ready.all(1).sum(),distinct=len(w),old=w.ready.sum(),
            old_traces=w.donor.nunique(),old_direct=w.direct.sum(),missing=len(q),jobs=q.job.nunique(),
            partial=q.partial.sum(),conflict=q.conflict.sum(),direct=t.direct.sum(),
            **{arm:ready[:,i].sum() for i,arm in enumerate(arms)}))
def queue(scope,t):
    # For nested native tails start at the earliest requested state.
    idx=np.unique(t[arms].values)
    w=u.iloc[idx]
    q=w[~w.ready].sort_values(['job','n']).drop_duplicates('job')
    q.to_csv(O/(scope+'_jobs.csv.gz'),index=False,compression={'method':'gzip','compresslevel':1,'mtime':0})
    if len(q)<5000:q.to_csv(O/(scope+'_jobs.csv'),index=False)
    if scope!='all':t.to_csv(O/(scope+'_states.csv'),index=False)
main=a[a.panel=='main']
matched=main[(main.src=='H115') & main.native_prefix & main.direct & (main.block>=32)]
for name,x in [('all',main),('with_diag',a),('diag',a[a.panel=='diag']),('H200',main[main.direct]),
        ('native',main[main.native_prefix]),('change',main[main.level>1]),('native115',matched),
        ('factorial',main[main.level==4]),('gate',main[main.gate==1])]:
    stats(name,x)
queue('all',main)
for c in ['src','depth','level','kind','Y']:
    for k,g in main.groupby(c):stats(f'{c}_{k}',g)
seed=lambda s:hashlib.sha256(('H180C|'+str(s)).encode()).hexdigest()
# One state per task and quantizer in each stratum, matching depth bin and prompt IDs.
iv=pd.read_csv(O/'inventory.csv').set_index('key')
samples=[]
for label,sub in [('Mixed4',matched[matched.level==4]),('Pure',matched[matched.kind=='Pure'])]:
    h=sub.copy()
    h['prompt']=h.key.map(iv.ids_sha)
    h['pick']=h['index'].map(seed)
    h=h.sort_values('pick').drop_duplicates(['uid','prompt','depth','mode'])
    h=h[h.groupby(['uid','prompt','depth'])['mode'].transform('nunique')==2]
    h['draw']=(h.uid+'|'+h.depth.astype(str)).map(seed)
    h=h.sort_values('draw').drop_duplicates(['uid','mode'])
    h['group']=label
    assert (h.groupby('uid').size()==2).all()
    stats('pool_'+label,h)
    samples.append(h)
pool=pd.concat(samples,ignore_index=True)
pool.to_csv(O/'C_pool.csv',index=False)
both=set(samples[0].uid)&set(samples[1].uid)
subset=sorted(both,key=seed)[:24]
if subset:
    t=pool[pool.uid.isin(subset)]
    stats('pilot',t);queue('pilot',t)
    print('both strata',len(both),'selected',len(subset))
else:
    t=pd.concat([h[h.uid.isin(sorted(set(h.uid),key=seed)[:24])] for h in samples])
    stats('pilot',t);queue('pilot',t)
for label,h in zip(['Mixed4','Pure'],samples):
    t=h[h.uid.isin(sorted(set(h.uid),key=seed)[:24])]
    stats('pilot_'+label,t);queue('pilot_'+label,t)
v=pd.DataFrame(counts)
v.to_csv(O/'budget.csv',index=False)
print(v[(v.scope=='all')|((v['mode']=='all')&v.scope.isin(['H200','native115','with_diag','factorial','pool_Mixed4','pool_Pure','pilot','pilot_Pure','pilot_Mixed4']))].to_string(index=False))
