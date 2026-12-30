"""Exploratory duration slopes at fixed follow-up. No exposure past the landmark."""
from pathlib import Path
import pandas as pd,numpy as np,os
from regression import fit,cell,holm,save
os.chdir(Path(__file__).parent)
p=pd.read_csv('panel.csv.gz')
x=p[p.grade & p.age.between(0,4)].sort_values(['tag','i']).copy()
x['extra']=x.groupby('tag').duration.cummax()-1
x['positive']=np.where(x.age>0,(x.obs-x.init_mu).clip(lower=0),0)
x['area']=x.groupby('tag').positive.cumsum()
tests=[];groups=[]
for (q,k),d in x[x.age.isin([2,4])].groupby(['quant','age']):
 assert d.uid.is_unique
 for e,j in d.groupby('extra'):
    groups.append(dict(q=q,horizon=k,extra=e,n=len(j),correct=int(j.native.sum()),rate=j.native.mean()))
 for target in ['native','d_rev','d_cue','d_repeat']:
    a=d[d[target].notna()].copy()
    bench=pd.get_dummies(a.bench,drop_first=True,dtype=float)
    for name,val in [('extra',a.extra),('mean_pp10',a.area*10/k)]:
        M=np.column_stack([val,np.ones(len(a)),np.log(a.i),a.logdepth,a.init_mu,a.init_excess,bench])
        assert np.linalg.matrix_rank(M)==M.shape[1]
        est,se,n=fit(M,100*a[[target]],a.uid)
        tests.append(dict(q=q,horizon=k,target=target,exposure=name,n=n,**cell(est[0,0],se[0,0],n)))
z=pd.DataFrame(tests);z['holm']=holm(z.p)
save(z,'dose.csv');save(groups,'dose_counts.csv')
print(z.query('target=="native"').round(3).to_string(index=False))
print('min Holm',min(z.holm))
