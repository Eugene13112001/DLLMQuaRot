"""Post-hoc sensitivity: refit on the top-two positions and on exact source-linked pairs."""
from fit import D,M,inputs,save,make
from predict import predict
import pandas as pd,numpy as np,hashlib
from scipy.linalg import solve
from scipy.stats import rankdata
t,v,n,dr,sim=inputs()
ft=make(t,v,n,dr,sim)
strict=t.exact&t.aligned&t.top2&(((t.left==t.key)&(t.ln==t.n))|((t.right==t.key)&(t.rn==t.n)))
raw=np.load(D/'pairs_bf16.npy')[t.slot.astype(int)]
t['strict_test']=strict
extra=D/'sensitivity_models';extra.mkdir(exist_ok=True)
oof=[];log=[]
for tag,pick in [('top2',t.top2),('strict',strict)]:
    for q in ['Q','K']:
        for f in range(5):
            tr=pick&(t['mode']!=q)&(t.fold!=f)
            te=pick&(t['mode']==q)&(t.fold==f)
            assert set(t.uid[tr]).isdisjoint(t.uid[te])
            if not te.any():continue
            u=t.loc[te,['row','id','uid','mode','kind','fold','strict_test','bound','delta']].copy()
            u['fit']=tag
            rec=dict(train=np.flatnonzero(tr),test=np.flatnonzero(te))
            for nm in ['A','C','G']:
                x=ft[nm].astype(np.float32)
                scale=float(np.sqrt((x[tr]**2).sum()/tr.sum()))
                z=x/scale
                h=z[tr].astype(float)
                w=h.T@solve(h@h.T+np.eye(len(h)),t.loc[tr,'bound'].values,assume_a='pos')
                rec[nm+'_scale']=scale
                rec[nm]=w.astype(np.float32)
                u[nm]=z[te]@rec[nm]
            file=extra/f'{tag}_cross_{q}_{f}.npz'
            np.savez_compressed(file,**rec)
            with np.load(file,allow_pickle=False) as mm:
                for nm in ['A','C','G']:
                    re=(ft[nm][te].astype(np.float32)/float(mm[nm+'_scale']))@mm[nm]
                    assert np.allclose(re,u[nm],atol=1e-6)
            log.append(dict(name=file.name,ntrain=tr.sum(),ntest=te.sum(),sha=hashlib.sha256(file.read_bytes()).hexdigest()))
            oof.append(u)
full=pd.read_csv(D/'predictions.csv.gz').query("route=='cross'")[['row','A','C','G']].merge(t[['row','id','uid','mode','kind','fold','strict_test','bound','delta','top2']],on='row')
oof.append(full[full.top2].assign(fit='all').drop(columns='top2'))
z=pd.concat(oof,ignore_index=True)
save(z,'strict_predictions.csv');save(log,'strict_models.csv')
rng=np.random.default_rng(12902)
stats=[]
for key,u in z.groupby('fit'):
    for scope,g in [('exact_origin',u[u.strict_test]),('top2',u)]:
        if key=='strict' and scope=='top2':continue
        for quant in ('all','Q','K'):
            for target in ['bound','delta']:
                w=g[g[target].abs().eq(1)&((quant=='all')|(g['mode']==quant))]
                y=w[target].gt(0).to_numpy()
                if min(y.sum(),(~y).sum())<3:continue
                ids,j=np.unique(w.uid,return_inverse=True)
                ns=len(ids);a=j[y];b=j[~y]
                weights=rng.multinomial(ns,np.ones(ns)/ns,size=10000).astype(float)
                den=weights[:,a].sum(1)*weights[:,b].sum(1)
                weights=weights[den>0];den=den[den>0]
                for nm in 'ACG':
                    s=w[nm].to_numpy()
                    delta=s[y,None]-s[~y][None,:]
                    mat=np.zeros((ns,ns))
                    np.add.at(mat,(a[:,None],b[None,:]),(delta>0)+.5*(delta==0))
                    point=mat.sum()/(len(a)*len(b))
                    boot=(weights@mat*weights).sum(1)/den
                    if nm=='A':base=point;baseboot=boot
                    lo,hi=np.quantile(boot,[.025,.975])
                    dl,dh=np.quantile(boot-baseboot,[.025,.975])
                    stats.append(dict(train=key,scope=scope,target=target,q=quant,model=nm,n=len(w),tasks=ns,auc=point,lo=lo,hi=hi,vs_A=point-base,dl=dl,dh=dh))
save(stats,'strict_metrics.csv')
print('Exact-origin',strict.sum(),'new models',len(log))
print(pd.DataFrame(stats).query("scope=='exact_origin' and q=='all' and target=='bound'").round(4).to_string(index=False))
