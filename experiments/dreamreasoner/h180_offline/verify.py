"""Audit every credited donor and shared continuation against the binary evidence."""
import hashlib,json,numpy as np,pandas as pd
from pathlib import Path
O=Path('out/h180_offline')
iv=pd.read_csv(O/'inventory.csv').set_index('key')
raw=np.memmap(O/'history.bin',mode='r',dtype='V32')
c=np.memmap(O/'choice.bin',mode='r',dtype='<i4')
a=pd.read_csv(O/'states.csv.gz',low_memory=False)
u=pd.read_csv(O/'actions_index.csv.gz',low_memory=False)
s=pd.read_csv(O/'budget.csv')
assert len(a.query("panel=='main'"))==663086 and iv.steps.sum()==len(raw)==len(c)
assert not (u.ready & u.conflict.astype(bool)).any()
for arm,pos,tok in [('A','q','tq'),('B','b','tb'),('C','q','qb'),('D','b','bb')]:
    v=u.iloc[a[arm]]
    assert (v.code.to_numpy()==1+a[pos]+32*a[tok]).all()
    assert np.array_equal(raw[a.addr.to_numpy()],raw[a.addr.to_numpy()[v.row]])
w=u[u.ready];t=iv.loc[w.donor]
assert (t.end_ok & (t['last'].to_numpy()<=w.n.to_numpy())).all()
idx=t.offset.to_numpy()+w.n.to_numpy()-1
assert np.array_equal(raw[idx],raw[a.addr.values[w.row]])
assert (np.where(c[idx]<0,-c[idx]-1,c[idx])==w.code.values).all()
q=u[~u.ready]
many=q[q.job.duplicated(keep=False)]
assert many.arm.eq('A').all() and many.groupby('job').key.nunique().max()==1
assert a.seg.iloc[many.row].groupby(many.job.to_numpy()).nunique().max()==1
for k in ['all','pilot','pilot_Pure','pilot_Mixed4']:
    selected=a[a.panel=='main'] if k=='all' else pd.read_csv(O/(k+'_states.csv'))
    target=u.iloc[np.unique(selected[list('ABCD')].values)]
    line=s[(s.scope==k)&(s['mode']=='all')].iloc[0]
    jobs=pd.read_csv(O/(k+'_jobs.csv.gz'))
    assert set(jobs.job)==set(target[~target.ready].job) and len(jobs)==line.jobs
    assert (target.ready.sum(),len(target))==(line.old,line.distinct)
    assert jobs.set_index('job').n.sort_index().equals(target[~target.ready].groupby('job').n.min().sort_index())
    if k=='pilot':
        assert selected['mode'].nunique()==2
        assert selected.groupby(['uid','group']).depth.nunique().max()==1
        assert selected.native_prefix.all() and selected.direct.all()
ctx=pd.read_csv(O/'AB_contexts.csv')
grid=pd.read_csv(O/'AB_queue.csv.gz')
assert len(grid)==len(ctx)*19 and not grid.duplicated(['key','n','quant','old_KV','recent_KV']).any()
assert not ctx.duplicated(['uid','depth']).any()
assert ctx.key.map(iv.edits).eq(0).all()
assert ctx.key.map(iv.sha).eq(ctx.source_sha).all()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=json.loads((O/'inputs.json').read_text())
for p,h in files.items():assert sha(Path(p))==h
v=dict(raw_traces=len(iv),steps=len(c),checked_donors=len(w),actions=len(u),contexts=len(ctx),jobs_AB=len(grid),
       history_sha=sha(O/'history.bin'),choice_sha=sha(O/'choice.bin'),replayed=False)
print(v)
(O/'validation.json').write_text(json.dumps(v,indent=2))
