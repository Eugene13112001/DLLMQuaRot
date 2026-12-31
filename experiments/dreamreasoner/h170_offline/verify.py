"""Rebuild answer contrasts from H148, verify all reported aggregates and exported panels."""
from pathlib import Path
import numpy as np,pandas as pd,scipy,sys,json,hashlib
O=Path('out/h170_offline')
def tab(name):return pd.read_csv(O/(name+'.csv'))
def gz(name):return pd.read_csv(O/(name+'.csv.gz'))
s=gz('traces')
coverage=pd.read_csv(O.parent/'h169_offline/coverage.csv')
assert len(coverage)==2724 and set(s.key)==set(coverage.loc[coverage.paired>0,'key'])
assert s.key.is_unique and len(s)==2329 and s.n.sum()==17101451 and s.steps.sum()==1028936
assert (s.net90==s.up-s.down).all() and (s.net90==s.q90-s.b90).all()
assert np.allclose(s.q-s.b,s.d,atol=2e-6)
c=gz('common')
assert len(c)==226 and (c.groupby('mode').n.sum()==75025).all() and (c.groupby('mode').steps.sum()==4527).all()
g=gz('gate_margins')
assert len(g)==31138 and not g.duplicated(['key','block','step']).any()
assert (g.bmax>.90).sum()==35 and (g.loc[g.bmax>.90,'mode']=='Q').all()
h=tab('H35_tasks')
assert h.uid.nunique()==113 and h.steps.sum()==756531
assert np.allclose(h.groupby('mode')['shift'].mean().loc[['Q','K']],[-.55316708,-.00367816])
for r in tab('conditional').query("scope=='all'").itertuples():
    a=g[g['mode']==r.mode]
    assert (len(a),a['diff'].sum(),a.fixed.sum(),a.spoiled.sum())==(r.n,r.m,r.f,r.l)
for _,group in tab('decomposition').groupby('scope'):
    a=group.set_index('metric').delta_pp
    assert np.isclose(a.net,a.frequency_component+a.repair_component+a.harm_component)
v=tab('variation')
assert np.allclose(v.total_ss,v.mean_ss+v.residual_ss)
assert v.query("scope=='gate'").steps.sum()==31138
assert len(tab('patches'))==78*36*8 and len(tab('native_pairs'))==291
a=pd.read_csv(O.parent/'h148_offline/outcomes.csv').query('primary')
p=a.pivot(index=['uid','bench'],columns='mode',values=['native','h17','delta','strict_pair'])
p.columns=['_'.join(x) for x in p.columns];p=p.reset_index()
assert len(p)==816 and not p.isna().any().any()
p['diff']=p.delta_Q-p.delta_K
p.to_csv(O/'answer_pairs.csv',index=False)
for r in tab('outcomes').itertuples():
    if r.scope not in ['all','strict','aime','omni','math','lcb']:continue
    j=p if r.scope=='all' else p[p.strict_pair_Q.astype(bool)] if r.scope=='strict' else p[p.bench==r.scope]
    y=j['diff'] if r.mode=='Q-K' else j['delta_'+r.mode]
    assert (len(j),sum(y>0),sum(y<0),y.sum())==(r.n,r.positive,r.negative,r.net)
tests=tab('tests')
z=tab('paired_values').groupby(['family','name']).value.agg(['mean','size'])
for r in tests.itertuples():
    row=z.loc[(r.family,r.name)]
    assert np.isclose(row['mean'],r.mean) and row['size']==r.n
for n in ['tests','models','sensitivity','local_links','variation_tests','decomposition']:
    t=tab(n)
    assert (t.p.between(0,1)&t.holm.between(0,1)&(t.holm>=t.p-1e-10)).all()
files=[O.parent/k for k in ['h169_offline/coverage.csv','h144_offline/inventory.py','h148_offline/outcomes.csv','h148_offline/panel.csv.gz','h168_diagnostics/states.csv','h168_diagnostics/H168_diagnostics88.zip']]
summary=dict(status='OK',python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,traces=len(s),steps=int(s.steps.sum()),positions=int(s.n.sum()),gates=len(g),paired_answers=len(p),recomputed_contrasts=len(tests),sha256={str(k.relative_to(O.parent)):hashlib.sha256(k.read_bytes()).hexdigest() for k in files})
(O/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
print(summary)
