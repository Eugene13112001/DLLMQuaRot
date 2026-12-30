"""Fixed cut and replay accounting. Comparisons among available recorded branches, not end-to-end accuracy."""
from audit import frame,cohorts,holm,save
from prepare import *
from scipy.stats import fisher_exact
rng=np.random.default_rng(14302)
def test(x):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 n=len(x);out=dict(tasks=n,p=np.nan,estimate=np.mean(x) if n else np.nan)
 j=x[x!=0];m=len(j);out['informative']=m
 if n<10 or m<1:return out
 if m<=16:
  sig=1.-2*((np.arange(2**m)[:,None]>>np.arange(m))&1)
  p=np.mean(abs(sig@j)>=abs(j.sum())-1.e-10)
 else:
  hits=sum(np.sum(abs((1-2*rng.integers(2,size=(2000,m)))@j)>=abs(j.sum())-1.e-10) for _ in range(25))
  p=(1+hits)/50001
 out['p']=p
 if m>=5:
  lo,hi=np.quantile(rng.choice(x,(5000,n)).mean(1),[.025,.975])
  out.update(lo=lo,hi=hi)
 return out
def run():
 f=frame()
 records=[];units=[];strata=[];bound=[];mech=[];sens=[]
 for scope,g in cohorts(f):
  if scope not in ('primary','isolated','exact','graded_fallback','all_picked','shared_tasks','top_two','no_follow'):continue
  for (m,k),z in g.groupby(['mode','kind']):
   if k=='unknown':continue
   at=dict(scope=scope,mode=m,kind=k)
   z=z.copy()
   z['gate']=z.high*z.delta
   z['always']=z.delta
   z['avoid']=z.gate-z.always
   z['actual_nonmerge']=1-z['merge']
   z['different_block']=1-z.final
   z['observed_change']=z.flip
   z['affected_pair']=z.pair
   z['affected_other']=z.third
   z['actual']=z.actual_nonmerge*z.delta
   z['high_only']=z.delta.where(z.high)
   z['other_only']=z.delta.where(~z.high)
   for key in ['gate','always','avoid','high_only','other_only','actual']:
    b=z.groupby('uid')[key].mean().dropna()
    records.append(dict(**at,contrast=key,family=scope+'_policy',rows=z[key].count(),net=z[key].sum(),**test(b)))
    units.append(b.rename('value').reset_index().assign(**at,contrast=key))
   if scope not in ['primary','isolated']:continue
   for name in ['high','actual_nonmerge','different_block']:
    for level,v in z.groupby(name):
     strata.append(dict(**at,flag=name,value=int(level),n=len(v),tasks=v.uid.nunique(),wins=(v.delta==1).sum(),losses=(v.delta==-1).sum(),right=v.goldA.sum(),net=v.delta.sum(),**v[['actual_nonmerge','affected_pair','affected_other','different_block','observed_change','fix','harm']].mean().to_dict()))
    for y in ['actual_nonmerge','affected_pair','affected_other','different_block','observed_change','fix','harm','delta']:
     if y==name:continue
     a=z.groupby(['uid',name])[y].mean().unstack().reindex(columns=[False,True] if name=='high' else [0,1]).dropna()
     x=a.iloc[:,1]-a.iloc[:,0]
     mech.append(dict(**at,exposure=name,metric=y,left=a.iloc[:,0].mean(),right=a.iloc[:,1].mean(),family=scope+'_'+name,**test(x)))
   for y in ['fix','harm','flip','sign']:
    w=z.dropna(subset=[y]).sort_values(['bl','step','id']).drop_duplicates('uid')
    a=pd.crosstab(w.high.astype(int),w[y].astype(int)).reindex(index=[0,1],columns=[0,1],fill_value=0)
    sens.append(dict(**at,metric=y,family=scope+'_exact',tasks=len(w),hi_yes=a.at[1,1],hi_no=a.at[1,0],rest_yes=a.at[0,1],rest_no=a.at[0,0],p=fisher_exact(a.values).pvalue))
 main=f[f.main143]
 for (m,k),g in main.groupby(['mode','kind']):
  for tag,z in [('high',g[g.high]),('rest',g[~g.high]),('all',g)]:
   # Bounds conditional on recorded grades, per selected event.
   lo=z.goldB.fillna(0)-z.goldA.fillna(1)
   hi=z.goldB.fillna(1)-z.goldA.fillna(0)
   bound.append(dict(mode=m,kind=k,subset=tag,rows=len(z),graded=z.graded.sum(),unknown=(~z.graded).sum(),net=z.delta.sum(),net_min=lo.sum(),net_max=hi.sum()))
 task=pd.concat(units)
 quant=[]
 for (scope,k,c),g in task[task.scope.isin(['primary','isolated'])].groupby(['scope','kind','contrast']):
  x=g.pivot(index='uid',columns='mode',values='value').reindex(columns=['K','Q']).dropna()
  quant.append(dict(scope=scope,kind=k,contrast=c,K=x.K.mean(),Q=x.Q.mean(),family=scope+'_paired',**test(x.K-x.Q)))
 for name,rows in [('policy',records),('mechanism',mech),('fisher',sens),('paired_quantizers',quant)]:
  r=holm(pd.DataFrame(rows));save(r,name+'.csv')
  if name=='policy':print(r.query("scope=='primary' and kind=='Pure'").round(5).to_string(index=False))
  if name=='mechanism':print(r.query("scope=='primary' and kind=='Pure' and exposure=='high'").round(5).to_string(index=False))
 save(task,'policy_tasks.csv.gz');save(strata,'stages.csv');save(bound,'unknown_bounds.csv')
if __name__=='__main__':run()
