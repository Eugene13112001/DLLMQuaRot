"""Independent checks for H146. Run without -O. No GPU or archive of raw trajectories needed."""
import json,sys,os,hashlib,platform
from pathlib import Path
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
if not __debug__:raise SystemExit('Run without -O')
archive='--archive' in sys.argv
if archive:
 for line in Path('SHA256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
def emit(df,f):
 if archive:pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(f),check_dtype=False)
 else:df.to_csv(f,index=False)
a=pd.read_csv('inventory.csv')
c=pd.read_csv('cases.csv')
p=pd.read_csv('arms.csv.gz',keep_default_na=False)
b=pd.read_csv('checks_b.csv.gz')
g=pd.read_csv('checks_a.csv.gz')
t=pd.read_csv('h20_check.csv')
budget=pd.read_csv('budget.csv')
v=pd.read_csv('catalog.csv')
assert len(a)==1962 and a.job.is_unique and c.job.is_unique and set(a.job)==set(c.job)==set(p.job)
assert len(p)==len(c)*7 and set(p.arm)==set('ABCDEFG') and not p.duplicated(['job','arm']).any()
assert len(b)==139632 and b.swap.sum()==32290 and len(g)==171953
assert len(v)==1412 and set(a.a_tag.dropna())==set(v.loc[v.primary.eq(1)|v.training,'tag'])
assert (b.pre==b.block+32-b.hidden).all() and (g.pre==g.block+32-g.hidden).all()
assert (g.groupby('tag').size().reindex(v.tag,fill_value=0).values==v.gates.values).all()
i=a.merge(c[['job','A_log_scope','first_B']],on='job')
m=i[i.cohort=='main']
assert len(m)==1714 and (m.groupby('uid')['mode'].nunique()==2).all()
assert (m.loc[m.swaps.eq(0),'A_length']==m.loc[m.swaps.eq(0),'B_length']).all()
assert (m.loc[m.swaps.eq(0),'native'].fillna(-1)==m.loc[m.swaps.eq(0),'h17'].fillna(-1)).all()
# Compare native and B decision sites and original token strictly through first change.
both=m[m.A_log_scope.isin(['full','partial'])]
x=b.merge(both[['emitted','first_B','key']],on='key')
x=x[(x.first_B.isna()|(x.pre<=x.first_B))&(x.pre<x.emitted)]
y=g.merge(both[['a_tag','first_B','key']],left_on='tag',right_on='a_tag')
y=y[y.first_B.isna()|(y.pre<=y.first_B)]
z=x.merge(y,on=['key','pre'],how='outer',indicator=True,validate='1:1')
assert (z['_merge']=='both').all() and (z.token==z.old_id).all() and (z.block_x==z.block_y).all()
assert (z.hidden_x==z.hidden_y).all()
j=p.merge(i[['job','first_B','swaps','A_length','emitted','A_log_scope','a_tag','key']],on='job',suffixes=('','_B'))
short=j[j.reason.eq('short_native')&(j.start<j.A_length+36)]
assert short.A_log_scope.eq('full').all() and (short.emitted<=short.start).all()
assert (j.loc[j.reason.eq('no_suffix_gate'),'A_log_scope']=='full').all()
assert j[j.reason.isin(['no_suffix_gate','short_native'])].known_native_gates.isin(['0','']).all()
assert j[j.reason.eq('no_earlier_swap')].eval('first_B < start').sum()==0
cuts=b[b.swap.eq(1)&b.pre.lt(4096)].groupby('key').size()
f=j[(j.cohort=='main')&(j.arm=='F')]
assert (f.key.map(cuts).fillna(0)==f.cap_G.astype(int)).all()
assert (f.loc[f.needs_job.eq(1),'swaps_B']>f.loc[f.needs_job.eq(1),'cap_G'].astype(int)).all()
assert len(t)==166 and t.cap_would_bind.sum()==43
assert set(t.job)==set(p.loc[p.source.eq('F20'),'job'])==set(p.loc[p.source.eq('D20'),'job'])
assert set(t.loc[t.cap_would_bind.eq(1),'job'])==set(p.loc[p.reason.eq('D_exceeds_cap'),'job'])
pilot=pd.read_csv('pilot_g_aime.csv')
assert len(pilot)==43 and pilot.uid.nunique()==31 and (pilot.changed>pilot.cap_G).all()
assert set(pilot.job)==set(p.loc[p.reason.eq('D_exceeds_cap'),'job'])
t['late_less']=(t.late_swaps<t.early_swaps).astype(int)
t['late_equal']=(t.late_swaps==t.early_swaps).astype(int)
emit(t.groupby('mode').agg(n=('job','size'),late_less=('late_less','sum'),late_equal=('late_equal','sum'),late_greater=('cap_would_bind','sum'),F_swaps=('early_swaps','sum'),D_swaps=('late_swaps','sum')).reset_index(),'h20_budget.csv')
control=m[m.conditional].copy()
control['refresh_if_strict']=control.swaps.gt(0).astype(int)
assert len(control)==488 and control.refresh_if_strict.sum()==362
emit(control[['job','A_ref','B_ref','swaps','A_length','B_length','refresh_if_strict']],'controls.csv')
r=pd.read_csv('queue_all.csv.gz',keep_default_na=False)
assert r.job_id.is_unique and not r.duplicated(['job','arm']).any()
assert p.reusable.eq(p.source.ne('')).all() and p.reusable.eq(p.request.eq('')).all()
assert p.needs_job.eq(p.request.eq(p.arm)).all()
req={(row.job,row.arm):row for row in r.itertuples()}
assert set(req)==set(map(tuple,p.loc[p.needs_job.eq(1),['job','arm']].values))
for row in p[p.reusable.eq(0)].itertuples():
    rep=req[row.job,row.request]
    assert row.arm in rep.covers.split('+')
    if row.followup:
        assert row.arm in ['F','G'] and row.depends
        assert all(not req[row.job,k].followup for k in row.depends.split('+'))
    if row.request!=row.arm:
        assert not row.needs_job and rep.start<row.start
        use=i[i.job.eq(row.job)].iloc[0]
        assert use.A_log_scope=='full' or (use.A_log_scope=='partial' and use.emitted>=row.start)
        assert not ((g.tag==use.a_tag)&(g.pre>=rep.start)&(g.pre<row.start)).any()
for stage in [1,2]:
 for name,ix in [('main',r.cohort=='main'),('extra',r.cohort!='main')]:
    f=pd.read_csv(f'plan_{name}_stage{stage}.csv',keep_default_na=False)
    assert set(f.job_id)==set(r[ix&r.followup.eq(stage-1)].job_id) and f.job_id.is_unique
assert (c.reused+c.stage1+c.stage2+c.merged==7).all()
for scope,ix in [('main',p.cohort=='main'),('all',p.job.ne('')),('bench_all',p.cohort!='training')]:
 for mode in ['Q','K','both']:
    w=p[ix&((p['mode']==mode)|(mode=='both'))]
    for v1 in budget[(budget.scope==scope)&(budget['mode']==mode)&(budget.bench=='any')].itertuples():
        u=w if v1.arm=='all' else w[w.arm.isin(list(v1.arm))]
        assert (v1.slots,v1.reuse,v1.conditional,v1.max_new,v1.stage2)==(len(u),u.reusable.sum(),u.conditional.sum(),u.needs_job.sum(),u.followup.sum())
        assert v1.slots==v1.reuse+v1.merged+v1.stage1+v1.stage2
main=c[c.cohort=='main']
ready=main.groupby('uid').reused.sum().eq(14)
pairs=pd.read_csv('paired_readiness.csv')
assert set(ready[ready].index)==set(pairs.loc[pairs.ready,'uid'])
assert (pairs.ready&pairs.conditional.eq(0)).sum()==166
emit(main.groupby('bench').agg(cases=('job','size'),reused=('reused','sum'),merged=('merged','sum'),stage1=('stage1','sum'),stage2=('stage2','sum')).reset_index(),'by_bench.csv')
log=dict(python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,observed_A_gates=len(g),observed_B_gates=len(b),B_swaps=int(b.swap.sum()),common_prefix_cases=len(both),matched_checks=len(z),h20_consistent=len(t),ready_tasks_both=int(ready.sum()),slots=len(p),reused=int(p.reusable.sum()),unique_queue=len(req),main_first=int(main.stage1.sum()),main_conditional=int(main.stage2.sum()))
if archive:
 previous=json.loads(Path('validation.json').read_text())
 assert all(log[k]==previous[k] for k in log.keys()-{'python','pandas','numpy'})
else:Path('validation.json').write_bytes((json.dumps(log,indent=2)+'\n').encode())
print('H146 OK',log)
