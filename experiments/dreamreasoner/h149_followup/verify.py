from pathlib import Path
import pandas as pd,numpy as np,sys,json,hashlib,os
from scipy.stats import binom
os.chdir(Path(__file__).parent)
if not __debug__:raise SystemExit('Run without -O')
if '--archive' in sys.argv:
 for row in Path('SHA256.txt').read_text().splitlines():
    h,f=row.split('  ',1)
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
x=pd.read_csv('events.csv').query("reason=='eligible'")
g=pd.read_csv('history.csv.gz')
m=pd.read_csv('matches.csv')
f=pd.read_csv('fixed.csv')
for q,u in x.groupby('quant'):
 rows=g[g.tag.isin(u.tag)]
 for r in f[f.q==q].itertuples():
    a=rows[rows.i==r.limit]
    t=u[u.tag.isin(a.tag)]
    hit=rows[rows.i.le(r.limit)&rows.jump16.ge(3)]
    p=t.tag.isin(hit.tag)
    assert len(t)==r.n and sum(p)==r.n1 and sum(t.native[p])==r.correct1 and sum(t.native[~p])==r.correct0
 for mode,w in m[m.q==q].groupby('mode'):
    assert w.alarm_id.is_unique and w.control_id.is_unique
    z=u.set_index('uid')
    a=z.loc[w.alarm_id];b=z.loc[w.control_id]
    assert (a.bench.values==b.bench.values).all() and (a.alarm==1).all() and (b.alarm==0).all()
    assert (a.native.values==w.correct1.values).all() and (b.native.values==w.correct0.values).all()
    for k in ['length','gates']:
        assert abs(np.log(a[k].values/b[k].values)).max()<=np.log(1.5)
    if mode=='rate':assert abs(a.value_rate.values-b.value_rate.values).max()<=.0300000001
 z=pd.read_csv('exposure.csv').query('q==@q')
 pr=z.p.iloc[0];j=np.arange(17)
 exact=(binom.pmf(j,16,pr)*binom.sf(j+2,16,pr)).sum()
 assert abs(exact-z.probability.iloc[0])<.005 and z.probability.is_monotonic_increasing
 print(q,'analytic 32',round(exact,4),'simulation',z.probability.iloc[0])
d=pd.read_csv('split.csv')
assert np.allclose(d.total,d.between+d.within)
print('Verified',len(x),'trajectories',len(m),'matched rows',len(f),'fixed horizons')
