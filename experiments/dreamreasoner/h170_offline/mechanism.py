"""Aggregate decomposition of the local BF16 position-match change. Whole task pairs resampled together."""
from pathlib import Path
import pandas as pd,numpy as np,orjson as js
from scipy.stats import binomtest
o=Path('out/h170_offline')
g=pd.read_csv(o/'gate_margins.csv.gz')
h=pd.read_csv(o/'H35_tasks.csv')
assert len(g)==31138 and len(h)==226
assert (g['diff']==g.category.isin(['fixed','other','miss'])).all()
assert (g['swap']==g.category.isin(['fixed','other','spoiled'])).all()
assert (g.qmax<=.60).all() and (g.qgap<=.02000000001).all()
rng=np.random.default_rng(17002)
names=['initial_mismatch','repair_given_mismatch','harm_given_match','net','frequency_component','repair_component','harm_component']
def compute(t):
    n,m,f,l=np.moveaxis(t,-1,0)
    a=m/n;r=f/m;s=l/(n-m);net=(f-l)/n
    assert np.allclose(net,a*r-(1-a)*s)
    da,dr,ds,dy=[x[...,0]-x[...,1] for x in [a,r,s,net]]
    freq=da*(r+s).mean(axis=-1);repair=dr*a.mean(axis=-1);harm=-ds*(1-a.mean(axis=-1))
    assert np.allclose(freq+repair+harm,dy)
    return 100*np.stack([da,dr,ds,dy,freq,repair,harm],axis=-1)
tests=[];totals=[];out=[]
for scope,u in [('all',g),('strict_margin',g[(g.tie==0)&(g.qgap>0)]),('under90',g[g.bmax<=.9]),('same_tokens',g[g.same_tokens==1])]:
    c=u.groupby(['uid','mode']).agg(n=('step','size'),m=('diff','sum'),f=('fixed','sum'),l=('spoiled','sum'))
    for mode in ['Q','K']:
        z=c.xs(mode,level='mode').sum()
        totals.append(dict(scope=scope,mode=mode,**z.to_dict(),repair=z.f/z.m,harm=z.l/(z.n-z.m),net=(z.f-z.l)/z.n))
    x=np.stack([c.xs(mode,level='mode').reindex(sorted(g.uid.unique()),fill_value=0).values for mode in ['Q','K']],axis=1)
    est=compute(x.sum(0))
    boot=compute(np.einsum('bi,ijk->bjk',rng.multinomial(len(x),np.ones(len(x))/len(x),size=20000),x))
    null=[]
    for i in range(25):
        sw=rng.integers(0,2,(2000,len(x)))
        q=x[:,0].sum(0)+sw@(x[:,1]-x[:,0])
        null.append(compute(np.stack([q,x.sum((0,1))-q],1)))
    perm=np.concatenate(null)
    for i,n in enumerate(names):
        tests.append(dict(scope=scope,metric=n,delta_pp=est[i],lo=np.quantile(boot[:,i],.025),hi=np.quantile(boot[:,i],.975),p=(1+sum(abs(perm[:,i])>=abs(est[i])-1e-12))/50001))
    if scope=='all':
        for i,k in enumerate(sorted(g.uid.unique())):out.append(dict(uid=k,**{name:val for name,val in zip(names[:4],compute(x[i])[:4])})) if (x[i,:,1]>0).all() and (x[i,:,0]>x[i,:,1]).all() else None
t=pd.DataFrame(tests)
p=t.p.sort_values()
t.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
for name,v in [('conditional',totals),('decomposition',t),('conditional_tasks',out)]:pd.DataFrame(v).to_csv(o/(name+'.csv'),index=False)
print(t[t.scope=='all'].round(6).to_string(index=False))
print(t[t.metric=='net'].round(6).to_string(index=False))
print(pd.DataFrame(totals).head(2).to_string(index=False))
