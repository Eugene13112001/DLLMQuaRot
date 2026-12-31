"""Paired quantizer contrast and independent crosschecks on frozen result tables."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js,itertools
from scipy.stats import binomtest
o=Path('out/h169_offline')
z=pd.read_csv(o/'coverage.csv').query("src=='H35'").copy()
assert z.steps.sum()==z.paired.sum()==756531
assert ((z.q90-z.bf90)==(z.early90-z.late90)).all()
x=z.assign(delta=(z.q90-z.bf90)/z.slots).pivot(index='uid',columns='mode',values='delta')
assert x.shape==(113,2) and not x.isna().any().any()
x['delta_Q_minus_K']=d=x.Q-x.K
x.to_csv(o/'threshold_comparison.csv')
ci=np.quantile(np.random.default_rng(16).choice(d.to_numpy(),(20000,len(d))).mean(1),[.025,.975])
p=binomtest(int((d<0).sum()),int((d!=0).sum())).pvalue
print(len(x),int((d<0).sum()),d.mean(),ci,p)
(o/'threshold_comparison.json').write_bytes(js.dumps(dict(tasks=len(x),negative=int((d<0).sum()),zero=int((d==0).sum()),mean=d.mean().item(),ci=ci.tolist(),two_sided_sign=float(p)),option=js.OPT_INDENT_2))
a=pd.read_csv(o/'H35_first.csv')
assert not a.duplicated(['key','block','slot']).any() and len(a)==2146
assert (a.pending>0).all() and (a.q_now+a.b_now>0).all()
assert (a.q_wrong==((a.qt!=a.target)&(a.q_now==1))).all() and (a.b_wrong==((a.bt!=a.target)&(a.b_now==1))).all()
for r in a.itertuples():
    for op in '+-*':
        if op not in r.eq:continue
        l,t=map(int,r.eq.split(op))
        gold={'+':l+t,'-':l-t,'*':l*t}[op]
        assert gold==r.truth and r.target==15+int(str(gold)[r.digit])
b=a[a.q_wrong+a.b_wrong>0]
assert len(b)==26 and (b.qt==b.bt).sum()==25
assert (b[b.difference==1].qc<.9).all()
v=a.groupby(['uid','mode']).difference.mean().groupby('uid').mean()
w=v[v!=0].to_numpy()
assert len(w)==9
prob=np.mean([abs(w@r)>=abs(w.sum())-1e-12 for r in itertools.product([-1,1],repeat=len(w))])
assert prob==0.24609375
missing=pd.read_csv(o/'source_aliases.csv')
assert missing.query("src=='Native' and same_raw.notna()").key.nunique()==180
assert pd.read_csv(o/'rank_coverage.csv').top_pairs.sum()==21966
assert not js.loads((o/'verification.json').read_bytes())['mismatches']
assert len(pd.read_csv(o/'all_probes.csv').query('designated==1'))==88
print('Verified arithmetic, first decisions, raw selector, sign flips, aliases, probes')
