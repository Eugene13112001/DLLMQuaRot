"""Independent replay of the saved statistical outputs from the exported event ledger."""
import numpy as np,pandas as pd,os,json,math,hashlib
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def read(k):return pd.read_csv(k,low_memory=False)
d=read('branches.csv.gz')
s=read('main.csv.gz')
assert len(d)==3670 and d.id.is_unique and d.state.nunique()==1944
assert d.graded.sum()==2640 and d.loc[d.graded,'state'].nunique()==1492
assert d.groupby('state').pick.sum().eq(1).all()
assert np.allclose(d.cross,d[['seed_14201','seed_14202','seed_14203']].mean(axis=1))
assert (d.high==d.cross.lt(.35)).all()
assert d.groupby('state').cross.nunique().max()==1
w=d[d.pick & d.ref.eq('B') & (d.masks>2)]
assert len(w)==1604 and len(s)==1199 and s.uid.nunique()==208
assert set(s.id)==set(w.dropna(subset=['goldA','goldB']).id)
assert (s.delta==s.goldB-s.goldA).all()
assert set(s[s.delta!=0].id)==set(read('changed_answers.csv').id)
assert len(s[s.delta==1])==114 and len(s[s.delta==-1])==98
assert len(read('missing_grades.csv.gz'))==1030
assert len(read('fixed_values.csv'))==37
a=read('primary.csv')
for v in a.itertuples():
 g=s[(s['mode']==v.mode)&(s.kind==v.kind)]
 if v.metric=='fix':g=g[g.goldA==0];y=g.goldB
 elif v.metric=='harm':g=g[g.goldA==1];y=1-g.goldB
 else:y=g.goldB-g.goldA
 assert len(g)==v.n and g.uid.nunique()==v.tasks
 weight=1/g.groupby('uid').id.transform('size').values
 X=np.c_[np.ones(len(g)),(1-g.cross.values)*4]
 lam=np.sqrt(weight)
 b=np.linalg.lstsq(X*lam[:,None],y.values*lam,rcond=None)[0]
 assert abs(b[1]-v.estimate)<1e-10
 if v.metric!='delta':
  r=1-g.cross.values
  j=y.values==1
  val=(weight[j]@((1+np.sign(r[j,None]-r[None,~j]))/2)@weight[~j])/(weight[j].sum()*weight[~j].sum())
  assert abs(val-v.auc)<1e-10
check=s[(s['mode']=='K')&(s.kind=='Pure')&s.high]
assert (len(check),check.uid.nunique(),int(check.fix.sum()),int(check.harm.sum()))==(118,89,12,3)
g=check.groupby('uid').delta.mean();u=g[g!=0].values
n=len(u)
prob=np.mean(np.abs((1.-2*((np.arange(2**n)[:,None]>>np.arange(n))%2))@u)>=abs(u.sum())-1e-10)
p=read('policy.csv').query("scope=='primary' and mode=='K' and kind=='Pure' and contrast=='high_only'").iloc[0].p
assert abs(prob-p)<1e-10
for v in read('decomposition.csv').itertuples():
 assert abs(v.net-v.composition-v.correction-v.regression)<1e-10
for v in read('mechanism.csv').query("scope=='primary' and exposure=='high' and kind=='Pure'").itertuples():
 z=s[(s['mode']==v.mode)&(s.kind==v.kind)].copy().assign(observed_change=s.delta.abs(),actual_nonmerge=1-s['merge'],different_block=1-s.final,affected_pair=s.pair,affected_other=s.third)
 a0=z[z.high].groupby('uid')[v.metric].mean()
 a1=z[~z.high].groupby('uid')[v.metric].mean()
 assert np.isclose((a0-a1).mean(),v.estimate)
totals={}
for name in ['policy','associations','paired_quantizers','mechanism','fisher','one_per_task']:
 t=read(name+'.csv')
 for _,g in t.groupby('family'):
  x=g.p.fillna(1).values
  for v in g.dropna(subset=['p']).itertuples():
   corr=min(1,max(q*(x>=q).sum() for q in set(x) if q<=v.p))
   assert abs(corr-v.holm)<1.e-9
 totals[name]=int(t.p.count())
res=dict(verified=True,raw=len(d),graded=int(d.graded.sum()),main=len(s),tasks=s.uid.nunique(),fixed=int(s.fix.sum()),spoiled=int(s.harm.sum()),K_Pure_p=prob,tests=totals)
Path('validation.json').write_text(json.dumps(res,indent=2)+'\n')
print(res)
