"""H174 sensitivity audit, descriptive covariance within tasks. Run from repository root."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from scipy.stats import ttest_1samp,binomtest
o=Path("out/h174_reference")
o.mkdir(exist_ok=True)
f=Path("out/h172_offline/H35.csv.gz")
h=hashlib.sha256(f.read_bytes()).hexdigest()
assert h+"  "+f.name in (f.parent/"SHA256.txt").read_text().splitlines()
d=pd.read_csv(f,usecols="uid mode state order token token_bf masks block g bg qmax bmax gate".split())
assert len(d)==454734 and not d.duplicated(["state","mode"]).any()
assert (d.query('order==0').token==d.query('order==0').token_bf).all()
rng=np.random.default_rng(174178)
result=[];tasks=[]
d["depth"]=np.digitize(d.block,[1024,4096,8192])
d["width"]=np.digitize(d.masks,[5,12,24])
for name,gap,score in [('Q4','g','qmax'),('BF','bg','bmax')]:
    d[name+'score']=np.digitize(d[score],np.arange(.2,.9,.1))
    d[name+'gap']=np.digitize(d[gap],[.01,.03,.07,.15,.3,.6])
strict=(d.g>0)&(d.bg>0)&(d.bmax<=.90)
for scope,sel in [('all',d.order.notna()),('strict',strict),('gate',d.gate==1)]:
    for strata in ['task','Q4','BF']:
        keys=['uid','mode']+([] if strata=='task' else [strata+'gap',strata+'score','depth','width'])
        for ref,col in [('Q4','token'),('BF','token_bf')]:
            z=d.loc[sel].copy()
            z['both']=z.order*z[col]
            v=z.groupby(keys).agg(n=('order','size'),x=('order','sum'),y=(col,'sum'),xy=('both','sum'))
            v=v[v.n>1].copy()
            v['S']=v.xy-v.x*v.y/v.n
            v['df']=v.n-1
            g=v.groupby(['uid','mode'])[['S','df','n']].sum()
            w=(100*g.S/g.df).unstack().dropna()
            for mode in 'QK':
                a=w[mode].values
                params=dict(scope=scope,strata=strata,reference=ref,mode=mode)
                tasks.extend(dict(**params,uid=k,excess_pp=x) for k,x in w[mode].items())
                n=int(g.xs(mode,level='mode').loc[w.index,'n'].sum())
                lo,hi=np.quantile(rng.choice(a,(20000,len(a))).mean(1),[.025,.975])
                p=ttest_1samp(a,0).pvalue
                pos=sum(a>1e-12);neg=sum(a< -1e-12)
                sign=binomtest(pos,pos+neg).pvalue if pos+neg else 1.
                result.append(dict(**params,rows=n,tasks=len(a),positive=pos,negative=neg,excess=a.mean(),lo=lo,hi=hi,p=p,sign=sign))
r=pd.DataFrame(result)
# Holm across both tests, both definitions, both quantizers, three panels and three adjustment choices.
p=r[['p','sign']].to_numpy().ravel()
i=np.argsort(p)
adj=np.zeros_like(p)
adj[i]=np.minimum(1,np.maximum.accumulate(p[i]*np.arange(len(p),0,-1)))
r[['holm','sign_holm']]=adj.reshape(-1,2)
old=pd.read_csv(f.parent/'conditional.csv')
for mode in 'QK':
    base=old.query("scope=='matched' and mode==@mode and metric=='excess_pp'").value.item()
    assert abs(r.query("scope=='all' and strata=='Q4' and reference=='Q4' and mode==@mode").excess.item()-base)<1e-9
r.to_csv(o/'audit.csv',index=False)
pd.DataFrame(tasks).to_csv(o/'tasks.csv',index=False)
(o/'source.sha256').write_text(h+'  '+str(f)+'\n')
print(r[['scope','strata','reference','mode','rows','tasks','positive','negative','excess','lo','hi','holm','sign_holm']].to_string(index=False,float_format=lambda x:f'{x:.4g}'))
