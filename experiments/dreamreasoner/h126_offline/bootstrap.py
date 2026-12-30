"""Independent paired resampling by UID. No refit; conditional inference on out-of-fold predictions."""
from stats import *
rng=np.random.default_rng(12608)
def resample(z,target,names):
    z=z[z.y.ne(0)] if target=='sign' else z
    y=z.y.eq(1).to_numpy() if target!='risk' else z.delayedA.eq(1).to_numpy()
    if min(y.sum(),(~y).sum())<1:return []
    uid,ix=np.unique(z.uid,return_inverse=True)
    k=len(uid);p,n=ix[y],ix[~y]
    C=rng.multinomial(k,np.full(k,1/k),size=5000).astype(float)
    den=(C@np.bincount(p,minlength=k))*(C@np.bincount(n,minlength=k))
    C=C[den>0];den=den[den>0]
    boot={};obs={}
    for name in names:
        s=z[name].to_numpy()
        obs[name]=auc(y,s,ix)[0]
        a=s[y];b=s[~y]
        count=np.empty((k,k))
        for i in range(k):
            # All negative comparisons per positive UID, including half credit for ties.
            ordered=np.sort(a[p==i])
            wins=len(ordered)-.5*(np.searchsorted(ordered,b,'left')+np.searchsorted(ordered,b,'right'))
            count[i]=np.bincount(n,weights=wins,minlength=k)
        assert np.isclose(count.sum()/(len(p)*len(n)),obs[name])
        boot[name]=((C@count)*C).sum(1)/den
    out=[]
    for name in names:
        lo,hi=np.quantile(boot[name],[.025,.975])
        d=dict(target=target,name=name,auc=obs[name],lo=lo,hi=hi,n=len(y),pos=len(p),tasks=k,valid=len(den))
        for ref in ('history','full','h125dynamic'):
            if ref in names and name!=ref:
                d['vs_'+ref]=obs[name]-obs[ref]
                d['lo_'+ref],d['hi_'+ref]=np.quantile(boot[name]-boot[ref],[.025,.975])
        out.append(d)
    return out
rows=[]
for group in ['answer','temporal','leader']:
    u,names=attach(group)
    for route,x in u.groupby('route'):
        if group!='answer' and route!='cross':continue
        if group=='answer':x=x[x.aligned]
        for q,k,g in groups(x):
            if q!='all' and (group!='leader' or k=='all'):continue
            for t in (['sign','risk'] if group=='answer' else ['revision']):
                methods=names if t!='risk' else ['risk']
                for r in resample(g,t,methods):rows.append(dict(group=group,route=route,quant=q,kind=k,**r))
    print(group,len(rows),flush=True)
d=pd.DataFrame(rows)
d.to_csv(O/'bootstrap.csv',index=False)
print(d.query("route=='cross' and quant=='all' and kind=='all' and name in ['full','pair','risk','time']")[['group','name','target','auc','lo','hi','vs_history','lo_history','hi_history']].round(5).to_string(index=False))
