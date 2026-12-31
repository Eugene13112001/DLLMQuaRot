"""Within-task residual co-occurrence and progression on a balanced panel."""
from association import *
from risk import auc
a=read('H35')
p=read('predictions').query("train==mode").copy()
rows=[];values=[];ranking=[]
def report(family,scope,mode,metric,t,scale=1):
    t=t.dropna()
    assert t.index.is_unique
    z=t.to_numpy()*scale
    boot=rng.choice(z,(10000,len(z))).mean(1)
    lo,hi=np.quantile(boot,[.025,.975])
    rows.append(dict(family=family,scope=scope,mode=mode,metric=metric,n=len(z),value=z.mean(),lo=lo,hi=hi,p=2*ndtr(-abs(z.mean()/boot.std(ddof=1)))))
    values.extend(dict(scope=scope,mode=mode,metric=metric,uid=k,value=v*scale) for k,v in t.items())
def stratify(x,scope,groups):
    t=x.copy()
    t['xy']=t.token*t.order
    keys=['mode','uid']+groups
    u=t.groupby(keys).agg(n=('xy','size'),x=('token','sum'),y=('order','sum'),xy=('xy','sum'))
    u=u[u.n>=2].copy()
    u['s']=u.xy-u.x*u.y/u.n
    u['nx']=u.n-1
    j=u.groupby(['uid','mode'])[['s','nx']].sum()
    c=(j.s/j.nx).unstack()
    for m in 'QK':report('residual',scope,m,'excess_pp',c[m],100)
    report('residual',scope,'Q-K','excess_pp',c.Q-c.K,100)
a['depth']=np.digitize(a.block,[1024,4096,8192])
a['confidence']=np.digitize(a.qmax,np.arange(.2,.9,.1))
a['gap']=np.digitize(a.g,[.01,.03,.07,.15,.3,.6])
a['width']=np.digitize(a.masks,[5,12,24])
stratify(a,'by_task',[])
stratify(a,'matched',['confidence','gap','depth','width'])
stratify(a[a.gate==1],'matched_gate',['confidence','gap','depth','width'])
for scope,x in p.groupby('group'):
    y=x.copy()
    y['bin_m']=np.digitize(y.m,[.001,.25,.5,.75,1,1.5,2])
    y['bin_g']=np.digitize(y.g,[.005,.015,.025,.04,.06,.10,.20,.40])
    stratify(y,'margins_'+scope,['src','bin_m','bin_g'])
    y['resid']=(y.token-y.logistic_token)*(y.order-y.logistic_order)
    for m,z in y.groupby('mode'):
        report('residual',scope,m,'oof_cov_pp',z.groupby('uid').resid.mean(),100)
# Compare same tasks that reach both windows in both quantizers.
early=a[a.block<1024];late=a[a.block>=4096]
def counts(t):
    return t.assign(xy=t.token*t.order).groupby(['uid','mode']).agg(n=('xy','size'),x=('token','sum'),y=('order','sum'),xy=('xy','sum')).unstack().dropna()
f=counts(early);l=counts(late);u=f.index.intersection(l.index)
panel=[];w=rng.multinomial(len(u),np.full(len(u),1/len(u)),size=10000)
for m in 'QK':
    x=f.loc[u].xs(m,axis=1,level=1).values;y=l.loc[u].xs(m,axis=1,level=1).values
    panel.append((res(y.sum(0))['phi']-res(x.sum(0))['phi'],res(w@y)['phi']-res(w@x)['phi']))
    print(m,len(u),res(x.sum(0))['phi'],res(y.sum(0))['phi'])
panel.append((panel[0][0]-panel[1][0],panel[0][1]-panel[1][1]))
for m,(z,v) in zip(['Q','K','Q-K'],panel):
    lo,hi=np.quantile(v,[.025,.975])
    rows.append(dict(family='length',scope='matched_depth',mode=m,metric='phi_late_minus_early',n=len(u),value=z,lo=lo,hi=hi,p=2*ndtr(-abs(z/v.std(ddof=1)))))
save(pd.concat([f.loc[u].stack(level=1).assign(window='early'),l.loc[u].stack(level=1).assign(window='late')]).reset_index(),'balanced_counts')
for name,q in [('forced',a),('gate',a[a.gate==1]),('outside',a[a.gate==0])]:
    for m,x in q.groupby('mode'):
        for gap in ['g','bg']:
            b=x.groupby('uid').apply(lambda d:auc(d.order.values,-d[gap].values),include_groups=False)
            report('ranking',name,m,gap+'_auc_above_half',b-.5)
            ranking.append(dict(scope=name,mode=m,gap=gap,steps=len(x),auc=auc(x.order.values,-x[gap].values),macro=b.mean()))
save(holm(rows),'conditional');save(values,'conditional_by_task');save(ranking,'H35_rank')
print(holm(rows).query("scope in ['matched','matched_gate','matched_depth','margins_gate']").round(6).to_string(index=False))
