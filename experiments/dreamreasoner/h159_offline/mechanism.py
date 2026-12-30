from features import *
from scipy.stats import binomtest
d,t=load('pair')
out=[];cl=[]
for l in layers:
 def f(side,k):return t[side+'_'+k+str(l)]
 p=d[['id','uid','key','mode','kind','mutual','grade','strict','domain']].copy()
 p['prob']=d[['ptL','ptR']].max(axis=1)
 p['conf_bin']=np.floor(p.prob*10)
 p['level']=l
 p['matching']=f('L','match')+f('R','match')
 p['same_pos']=f('L','shared')
 p['same_prior_block']=((d.bl-f('L','pos')-1)//32==(d.bl-f('R','pos')-1)//32).astype(int)
 p['adjacent_prior']=((f('L','pos')-f('R','pos')).abs()==1).astype(int)
 p['same_prior_id']=(f('L','id')==f('R','id')).astype(int)
 p['both']=p.matching.eq(2).astype(int)
 p['none']=p.matching.eq(0).astype(int)
 p=p[t.prior>0]
 out.append(p)
 for name,q in [('all',p),*p.groupby('kind'),*p.groupby('mode')]:
  for k in ['same_pos','same_prior_block','same_prior_id','adjacent_prior','both','none']:
   for label in ['mutual','grade']:
    g=q[q[label].notna()]
    y=g[label].values;flag=g[k].values.astype(int)
    if len(set(flag))!=2:continue
    ix=g.groupby('conf_bin')[k].transform('mean').to_numpy()
    a=flag==1;r=~a
    def diff(a,r):
     return y@a/a.sum()-y@r/r.sum(),a*(y-y@a/a.sum())/a.sum()-r*(y-y@r/r.sum())/r.sum()
    raw,_=diff(a,r)
    w=a*(1-ix);v=r*ix
    if not w.sum() or not v.sum():continue
    # Residualize both exposure and outcome within confidence bins, cluster sandwich by task.
    z=flag-ix;u=y-g.groupby('conf_bin')[label].transform('mean').to_numpy()
    beta=z@u/(z@z)
    infl=z*(u-z*beta)/(z@z)
    assert np.isclose(beta,diff(w,v)[0])
    count=len(set(g.uid[a]))>=5 and len(set(g.uid[r]))>=5 and min(y.sum(),len(y)-y.sum())>=5
    count=count and min(y[a].sum(),y[r].sum(),a.sum()-y[a].sum(),r.sum()-y[r].sum())>=5
    info=contrast(pd.factorize(g.uid)[0],beta,infl) if count else dict(delta=beta)
    cl.append(dict(group=name,layer=l,label=label,name=k,n1=a.sum(),yes=y[a].sum(),n0=r.sum(),no=y[r].sum(),raw=raw,overlap=((ix>0)&(ix<1)).sum(),**info))
save(pd.concat(out),'pair_links.csv.gz');save(adjust(pd.DataFrame(cl),['label']),'pair_tests.csv')
print(get('pair_tests.csv').query('group=="all" and label=="mutual"').nsmallest(6,'p').round(5).to_string(index=False))
