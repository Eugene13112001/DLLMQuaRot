"""Within-pass decomposition. Errors in pmax, in probability units."""
import numpy as np,pandas as pd,gzip,orjson as js,hashlib
from pathlib import Path
o=Path('out/h170_offline')
root=next((Path.home()/'Downloads').glob('dream_h35_bf*'))
rows=[]
hashes=pd.read_csv('out/h169_offline/coverage.csv').query("src=='H35'").set_index('key').sha
for i,r in enumerate(pd.read_csv(o/'H35_tasks.csv').itertuples()):
    raw=(root/(r.key_35+'.jsonl.gz')).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==hashes.at[r.key_35]
    t=list(map(js.loads,gzip.decompress(raw).splitlines()))
    n=np.array([len(x['hidden']) for x in t]);b=np.array([x['block'] for x in t]);j=n.cumsum()-n
    q,y=[np.concatenate([x[k] for x in t]) for k in ['probs','bf_probs']]
    dif=q-y;offset=np.add.reduceat(dif,j)/n
    mean_ss=n*offset**2;total=np.add.reduceat(dif**2,j);res=total-mean_ss
    assert np.allclose(res,np.add.reduceat((dif-np.repeat(offset,n))**2,j))
    assert np.isclose(dif.sum(),r.d)
    gate=np.array([x['gate'] for x in t])
    for name,mask in [('multiple',n>=2),('gate',gate),('early',(b>=0)&(b<256)&(n>=2)),('late',(b>=2048)&(b<4096)&(n>=2))]:
        if not mask.any():continue
        N=n[mask].sum();s=total[mask].sum();u=mean_ss[mask].sum();v=res[mask].sum()
        if s==0:continue
        rows.append(dict(uid=r.uid,mode=r.mode,scope=name,n=N,steps=mask.sum(),total_ss=s,mean_ss=u,residual_ss=v,rms_common=100*np.sqrt(u/N),rms_relative=100*np.sqrt(v/N),relative_share=100*v/s))
    if i%80==0:print(i,flush=True)
d=pd.DataFrame(rows);d.to_csv(o/'variation.csv',index=False)
rng=np.random.default_rng(17003);out=[]
for k,g in d.groupby('scope'):
    for metric in ['rms_common','rms_relative','relative_share']:
        w=g.pivot(index='uid',columns='mode',values=metric).dropna()
        x=(w.Q-w.K).values
        null=np.abs((rng.integers(2,size=(50000,len(x)),dtype=np.int8)*2-1)@x)
        p=(1+(null>=abs(x.sum())-1e-12).sum())/50001
        lo,hi=np.quantile(rng.choice(x,(10000,len(x))).mean(axis=1),[.025,.975])
        out.append(dict(scope=k,metric=metric,n=len(x),Q=w.Q.mean(),K=w.K.mean(),delta=x.mean(),lo=lo,hi=hi,p=p))
v=pd.DataFrame(out)
p=v.p.sort_values()
v.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.to_numpy()*np.arange(len(p),0,-1)))
v.to_csv(o/'variation_tests.csv',index=False)
print(v.round(5).to_string(index=False))
