from fit import D,save
import pandas as pd,numpy as np
from scipy.stats import mannwhitneyu
z=pd.read_csv(D/'strict_predictions.csv')
rng=np.random.default_rng(12903)
records=[]
for fit,g in z.groupby('fit'):
    for q in ['all','K','Q']:
        for k in ['all','Pure','Mixed']:
            w=g[((g['mode']==q)|(q=='all'))&((g.kind==k)|(k=='all'))]
            if not len(w):continue
            u=w.dropna(subset=['delta'])
            v=w[w['bound']!=0]
            ids,i=np.unique(u.uid,return_inverse=True)
            W=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=10000).astype(float) if len(ids)>0 else None
            for name in 'ACG':
                act=u[name]>0
                action=np.where(act,u.delta,0)
                a=v[v['bound']==1][name];b=v[v['bound']==-1][name]
                score=mannwhitneyu(a,b,method='asymptotic').statistic/len(a)/len(b) if len(a)*len(b) else np.nan
                rec=dict(fit=fit,q=q,kind=k,model=name,n=len(w),known=len(v),auc=score,graded=len(u),tasks=len(ids),choose_B=act.sum(),
                    gains=sum(action==1),harms=sum(action==-1),net=action.sum(),force_B=u.delta.sum())
                if len(ids)>=10:
                    for m,vs in [('Abranch',action),('Bbranch',action-u.delta),('scalar',action-np.where(u.A>0,u.delta,0))]:
                        eff=W@np.bincount(i,weights=vs)/(W@np.bincount(i))
                        if np.std(eff)>1e-10:
                            lo,hi=np.quantile(eff,[.025,.975])
                            rec[m+'_lo']=lo;rec[m+'_hi']=hi
                records.append(rec)
save(records,'top2_policy.csv')
print(pd.DataFrame(records).query("fit=='top2' and q=='all' and (model=='G' or kind=='all')").round(4).to_string(index=False))
