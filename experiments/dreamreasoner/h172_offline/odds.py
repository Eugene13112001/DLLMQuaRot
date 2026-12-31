"""Paired Mantel-Haenszel odds ratios for same-state events in coarse strata."""
from association import *
rows=[];terms=[]
def compare(t,family,scope,cols):
    x=t.assign(xy=t.token*t.order)
    z=x.groupby(['uid','mode']+cols).agg(n=('token','size'),t=('token','sum'),o=('order','sum'),b=('xy','sum'))
    z['ad']=z.b*(z.n-z.t-z.o+z.b)/z.n
    z['bc']=(z.t-z.b)*(z.o-z.b)/z.n
    d=z.groupby(['uid','mode'])[['ad','bc']].sum().unstack().dropna()
    terms.append(d.stack(level=1).reset_index().assign(scope=scope))
    w=rng.multinomial(len(d),np.ones(len(d))/len(d),size=10000)
    pairs=[]
    for mode in 'QK':
        v=d.xs(mode,axis=1,level=1).values
        pairs.append((np.log(v[:,0].sum()/v[:,1].sum()),np.log((w@v[:,0])/(w@v[:,1]))))
    pairs.append((pairs[0][0]-pairs[1][0],pairs[0][1]-pairs[1][1]))
    for mode,(est,b) in zip(['Q','K','Q/K'],pairs):
        lo,hi=np.quantile(b,[.025,.975])
        rows.append(dict(family=family,scope=scope,mode=mode,n=len(d),odds_ratio=np.exp(est),lo=np.exp(lo),hi=np.exp(hi),p=2*ndtr(-abs(est/b.std(ddof=1)))))
a=read('H35')
a['depth']=np.digitize(a.block,[1024,4096,8192])
a['confidence']=np.digitize(a.qmax,np.arange(.2,.9,.1))
a['gap']=np.digitize(a.g,[.01,.03,.07,.15,.3,.6])
a['width']=np.digitize(a.masks,[5,12,24])
for scope,d in [('forced',a),('gate',a[a.gate==1])]:
    compare(d,'H35',scope+'_by_task',[])
    compare(d,'H35',scope+'_matched',['confidence','gap','depth','width'])
p=read('predictions').query("train==mode and group=='gate'").copy()
p['bin_m']=np.digitize(p.m,[.001,.25,.5,.75,1,1.5,2])
p['bin_g']=np.digitize(p.g,[.005,.015,.025,.04,.06,.10,.20,.40])
compare(p,'H64_84','margins',['src','bin_m','bin_g'])
save(pd.concat(terms),'odds_terms');save(holm(rows),'odds')
print(holm(rows).round(5).to_string(index=False))
