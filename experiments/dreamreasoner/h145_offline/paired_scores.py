from common import *
from ridge import auc
rng=np.random.default_rng(14506)
a=panel()
pred=pd.read_csv('predictions.csv.gz')
diag=pd.read_csv('diagnostic_predictions.csv.gz')
out=[]
for scope in ['summary','raw','strict','common_domain']:
 b=pred[(pred.scope==scope)&(pred.route=='cross')]
 ids=b[b.uid.duplicated()].uid
 z=b[b.uid.isin(ids)]
 assert len(z)==2*len(ids)
 for m in 'QK':
    r=z[z['mode']==m]
    for target in ['native','h17','delta']:
        d=diag[(diag.scope==scope)&(diag['mode']==m)&(diag.target==target)&diag.uid.isin(ids)]
        if target=='delta':d=r.rename(columns={'delta':'y','combined':'prefix'})
        if d.empty:continue
        y=d.y.to_numpy()
        def report(name,v):
            sims=np.array([auc(y[i],v[i]) for i in rng.integers(len(y),size=(3000,len(y)))])
            lo,hi=np.nanpercentile(sims,[2.5,97.5])
            out.append(dict(scope=scope,mode=m,target=target,method=name,n=len(y),nonzero=sum(y!=0),
              auc=auc(y,v),lo=lo,hi=hi))
        for k in ['local','prefix']:report(k,d[k].to_numpy())
save(out,'paired_scores.csv')
print(pd.DataFrame(out).query("method=='prefix'").round(3).to_string(index=False))
# Count later decisions separately. They do not have a known control from the same prefix.
h=pd.read_csv('timing_input.csv.gz')
h=h[h.key.isin(a[a.eligible].key)&(h.swap==1)].sort_values(['key','pass_id'])
h['first']=~h.key.duplicated()
h['period']=pd.cut(h.block,[-1,1023,4095,8191,24576],labels=['0-1k','1-4k','4-8k','8k+'])
cnt=h.groupby(['mode','period'],observed=True).agg(swaps=('key','size'),traces=('key','nunique'),first=('first','sum')).reset_index()
print(cnt)
save(cnt,'timing.csv')
