"""Exploratory diagnostic: predicting a failed trajectory vs choosing a strategy. Exclude local BF signals."""
from ridge import *
rng=np.random.default_rng(14505)
pr=[];tests=[];models=[]
for scope in ['summary','raw','common_domain']:
 d=s[scope].sort_values(['uid','mode']).reset_index(drop=True)
 add=['passes32','gate_rate','gate_max']
 if scope!='summary':add+=['unc','all_unc','revision','write_change','close','peak','burst']
 basic=controls+['hidden','gap','top','step']
 for m in 'QK':
    folds=list(runs(d,'cross',m))
    te=np.where(d['mode'].eq(m))[0]
    for target in ['native','h17','delta']:
        y=d[target].to_numpy(float)
        if target!='delta':y=1-2*y
        info=dict(scope=scope,mode=m,target=target)
        r=d.loc[te,['uid','key','bench']].copy().assign(**info,y=y[te])
        for method,cols in [('depth',controls),('local',basic),('prefix',basic+add)]:
            x=d[cols].to_numpy(float)
            for tr,t,f in folds:
                b=fit(x[tr],y[tr],np.ones(len(tr)))
                models.append(dict(**info,model=method,fold=f,intercept=b[0],**dict(zip(cols,b[1:]))))
                r.loc[t,method]=b[0]+x[t]@b[1:]
        pr.append(r)
        # One out-of-fold row per task per quantizer. Conditional bootstrap of fixed scores.
        z=r[r.y!=0]
        v=z.y.to_numpy();xx=z[['depth','local','prefix']].to_numpy()
        def effect(v,xx):
            u=[auc(v,p) for p in xx.T]
            return u+[u[2]-u[1]]
        obs=effect(v,xx)
        boot=np.asarray([effect(v[i],xx[i]) for i in rng.integers(len(v),size=(2000,len(v)))])
        for j,k in enumerate(['depth','local','prefix','gain']):
            lo,hi=np.nanpercentile(boot[:,j],[2.5,97.5]);se=np.nanstd(boot[:,j],ddof=1)
            p=2*stats.norm.sf(abs(obs[j]-(0 if j==3 else .5))/se)
            tests.append(dict(**info,method=k,n=len(v),auc=obs[j],lo=lo,hi=hi,p=p))
save(models,'diagnostic_models.csv.gz')
save(pd.concat(pr),'diagnostic_predictions.csv.gz')
t=pd.DataFrame(tests);t['holm']=holm(t.p)
save(t,'diagnostic.csv')
print(t[t.method.isin(['prefix','gain'])&t.scope.isin(['summary','raw'])].round(4).to_string(index=False))
