"""Paired task resampling with ridge refit. Frozen H64 axes and original task folds."""
from fit import *
from stats import adjust,pvalue
from scipy.linalg import cho_factor,cho_solve
from time import perf_counter
def run(rep=2500):
    t,raw=load()
    y=t.bound.to_numpy(float)
    names=models[:7]
    uid=np.unique(t.uid,return_inverse=True)[1]
    designs=[]
    for src in ['Q','K']:
        ft=features(t,raw,src)
        gram=ft['A']@ft['A'].T
        for plan,_,f,train,test in splits(t):
            if plan!='all':continue
            tr=np.where(train&(t['mode'].values==src))[0]
            te=np.where(test&(t['mode'].values!=src))[0]
            designs.append((tr,te,gram[np.ix_(tr,tr)],gram[np.ix_(te,tr)],[(k,ft[k][tr],ft[k][te]) for k in names[1:]]))
    rng=np.random.default_rng(132501)
    groups=['All','Pure','Mixed']
    gr=[np.where((t.bound!=0)&((t.kind==g)|(g=='All')))[0] for g in groups]
    obs=pd.read_csv(D/'scores.csv.gz').query("plan=='all' and route=='cross'").sort_values('row')
    scores=np.zeros((rep+1,len(t),len(names)))
    dist=np.zeros((rep+1,3,len(names)))
    counts=np.ones((rep+1,uid.max()+1),dtype=np.int16)
    counts[1:]=rng.multinomial(counts.shape[1],np.ones(counts.shape[1])/counts.shape[1],rep)
    start=perf_counter()
    def lin(mat,v):
        return cho_solve(cho_factor(mat,overwrite_a=True,check_finite=False),v,check_finite=False)
    for n,w in enumerate(counts[:,uid]):
        pred=scores[n]
        for tr,te,g,h,small in designs:
            idx=np.flatnonzero(w[tr])
            wt=w[tr[idx]].astype(float)
            m=g[np.ix_(idx,idx)]
            lam=(m.diagonal()@wt)/wt.sum()
            m.flat[::len(m)+1]+=lam/wt
            pred[te,0]=h[:,idx]@lin(m,y[tr[idx]])
            ii=np.repeat(idx,wt.astype(int))
            for j,(k,x,z) in enumerate(small,1):
                a=x[ii]
                rms=scale_design(k,a)
                b=a/rms
                val=lin(b.T@b+np.eye(b.shape[1]),b.T@y[tr[ii]])/rms
                pred[te,j]=z@val
        if n==0:assert abs(pred-obs[names].values).max()<1.e-9
        for i,ix in enumerate(gr):
            o=ix[np.argsort(pred[ix],axis=0)]
            pos=w[o]*(y[o]>0);neg=w[o]-pos
            assert np.all(np.diff(np.take_along_axis(pred,o,axis=0),axis=0)>0)
            dist[n,i]=(neg.cumsum(0)*pos).sum(0)/(pos.sum(0)*neg.sum(0))
        if n%500==0:print(n,round(perf_counter()-start,1),flush=True)
    np.savez_compressed(D/'bootstrap.npz',counts=counts,uids=np.unique(t.uid).astype(str),auc=dist,kinds=groups,models=names)
    out=[]
    for i,kind in enumerate(groups):
        for j,k in enumerate(names):
            a=dist[:,i,j];d=a-dist[:,i,0]
            lo,hi=np.quantile(a[1:],[.025,.975]);dl,dh=np.quantile(d[1:],[.025,.975])
            out.append(dict(kind=kind,model=k,auc=a[0],lo=lo,hi=hi,delta=d[0],dlo=dl,dhi=dh,vs_chance=pvalue(a[1:]-.5,a[0]-.5),
                            vs_A=pvalue(d[1:],d[0]) if j else np.nan,boot=rep))
    st=pd.DataFrame(out)
    adjust(st,st.model.notna(),'vs_chance','holm21');adjust(st,st.model.notna(),'vs_A','holm18')
    save(st,'refit.csv')
if __name__=='__main__':run()
