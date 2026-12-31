"""Independent verification of inclusion, algebra, local effects, grades and task tests."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json,hashlib,scipy,orjson
O=Path('out/h171_offline');R=O.parent
def read(n):return pd.read_csv(O/n,low_memory=False)
d=read('gates.csv.gz')
assert len(d)==31138 and d.uid.nunique()==113
assert (d['swap']==(d.a!=d.chosen)).all() and (d['proposal']==(d.a!=d.local)).all()
assert (d['swap']==((d.local!=d.a)&(d.lgap>=1))).all()
assert (d.net==((d.chosen==d.bf).astype(int)-(d.a==d.bf).astype(int))).all()
assert (d['swap'].sum(),d.proposal.sum())==(7008,11128)
for q in ['q','l']:
    assert np.allclose(d[q+'_common']**2+d[q+'_relative']**2,d[q+'_rms']**2,atol=1e-8)
assert (d.groupby('mode').net.sum().to_dict()=={'Q':886,'K':660})
a=read('all_outcomes.csv')
h=read('all_checks.csv.gz')
assert len(h)==139632 and h['swap'].sum()==32290 and len(a)==1714
assert len(a[a.primary])==1632 and len(a[a.primary].uid.unique())==816
assert (a[a.grade].delta==a[a.grade].h17-a[a.grade].native).all()
for m,y in [('Q',(56,35)),('K',(47,34))]:
    v=a[(a['mode']==m)&a.primary].delta
    assert (sum(v==1),sum(v==-1))==y
p=read('prefix.csv.gz')
assert len(p)==4717 and p['swap'].sum()==978 and read('prefix_audit.csv').status.eq('matched').all()
assert (p.groupby('key')['swap'].sum()<=1).all()
q=p.merge(d,on=['key','n'],suffixes=('_115','_35'),validate='1:1')
print('H115-H35',len(q),'state',sum(q.state_115==q.state_35))
assert (q.state_115==q.state_35).all()
assert np.allclose(q.net_115,q.net_35) and np.allclose(q.gain_115,q.gain_35)
for col in ['qgap','lgap','bgap']:assert np.allclose(q[col+'_115'],q[col+'_35'])
assert len(read('leave_two_out.csv.gz'))==6527
assert read('h82_audit.csv').full_as_local.sum()==81823
z=read('task_metrics.csv');v=z[z.scope=='full']
ref=pd.read_csv(R/'h170_offline/variation.csv').query("scope=='gate'")
j=v.merge(ref,on=['uid','mode'],validate='1:1')
assert len(j)==226 and np.allclose(j.q_common,j.rms_common) and np.allclose(j.q_relative,j.rms_relative)
assert np.allclose(j.steps,j.events)
r=read('tests.csv')
k=['family','scope','mode','metric']
w=read('task_contrasts.csv.gz').groupby(k).value.agg(['mean','size']).reset_index()
x=r.merge(w,on=k,validate='1:1')
assert len(x)==len(r) and np.allclose(x.mean_x,x.mean_y) and (x.n==x['size']).all()
for name in ['models','tests','robust']:
    b=read(name+'.csv')
    assert (b.p.between(0,1)&b.holm.between(0,1)&(b.holm>=b.p-1e-10)).all()
    for _,y in b.groupby('family' if 'family' in b else lambda _:0):
        y=y.sort_values('p')
        assert np.allclose(y.holm,(y.p*np.arange(len(y),0,-1)).cummax().clip(upper=1))
paths=['h169_offline/coverage.csv','h111_offline/coverage.csv','h103_offline/checks.csv.gz','h144_offline/inventory.py','h104_offline/reader.py','h148_offline/outcomes.csv','h148_offline/panel.csv.gz','h119_offline/input/h117_h17_checks.csv.gz','h170_offline/variation.csv']
sha={k:hashlib.sha256((R/k).read_bytes()).hexdigest() for k in paths}
out=dict(valid=True,checks=len(d),swaps=int(d['swap'].sum()),h115_overlap=len(q),contrasts=len(r),models=len(read('models.csv')),robust=len(read('robust.csv')),versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,orjson=orjson.__version__),sha=sha)
(O/'validation.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('OK',len(r),out['models'],out['robust'])
