"""Paired task-level links to local outcomes. Positive x = larger QuMix deficit."""
import numpy as np,pandas as pd
from scipy.stats import t
from pathlib import Path
o=Path('out/h170_offline')
rows=[]
for name,source in [('H35','H35_tasks'),('H115','native_audit')]:
    d=pd.read_csv(o/(source+'.csv'))
    z=d[d['mode']=='Q'].merge(d[d['mode']=='K'],on=['uid','bench'],suffixes=('_Q','_K'),validate='1:1')
    ycols=['rank_disagree','swap_rate']+(['gain_rate','rank_cost'] if name=='H35' else [])
    for col in ['shift','absolute']+(['threshold'] if name=='H35' else []):
        for y in ycols:
            a=z.dropna(subset=[y+'_Q',y+'_K'])
            x=(a[col+'_K']-a[col+'_Q'])*(-1 if col=='absolute' else 1)
            target=(a[y+'_Q']-a[y+'_K']).values
            for joint in ([False,True] if col=='shift' else [False]):
                control=[a.loglen_Q-a.loglen_K,pd.get_dummies(a.bench,drop_first=True,dtype=float)]
                if joint:control.append(a.absolute_Q-a.absolute_K)
                X=np.column_stack([np.ones(len(x)),(x-x.mean())/x.std(),*control])
                assert np.linalg.matrix_rank(X)==X.shape[1]
                l=np.linalg.pinv(X);coef=l@target;h=(l.T*X).sum(1)
                assert h.max()<.99999
                se=np.linalg.norm(l[1]*(target-X@coef)/(1-h))
                df=len(a)-len(coef);b=coef[1];r=t.ppf(.975,df)*se
                rows.append(dict(scope=name,metric=col,outcome=y,adjust_absolute=joint,n=len(a),coef=b,low=b-r,high=b+r,p=2*t.sf(abs(b/se),df)))
a=pd.DataFrame(rows)
p=a.p.sort_values()
a.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
a.to_csv(o/'local_links.csv',index=False)
print(a.round(5).to_string(index=False))
