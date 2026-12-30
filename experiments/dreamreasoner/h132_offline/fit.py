"""H132 ridge models. Each prediction uses only two pre-choice vectors and K4/V4 observables."""
import numpy as np,pandas as pd,scipy,platform,hashlib,json
from pathlib import Path
from scipy.linalg import solve
D=Path(__file__).resolve().parent
models=list('ABCDEFG')+['scalar','L8']
sources=['Q','K','both']
def save(t,name):
    pd.DataFrame(t).to_csv(D/name,index=False,lineterminator='\n',float_format='%.14g',compression={'method':'gzip','mtime':0} if str(name).endswith('.gz') else None)
def load():
    t=pd.read_csv(D/'pairs.csv')
    v=np.load(D/'pairs.npy',allow_pickle=False)
    assert len(t)==745 and all(hashlib.sha256(a.tobytes()).hexdigest()==h for a,h in zip(v,t.sha))
    return t,v
def features(t,raw,mode,rev=False):
    a,b,p,q=(t.B,t.A,t.b_p0,t.a_p0) if rev else (t.A,t.B,t.a_p0,t.b_p0)
    v=(raw.astype(np.uint32)<<16).view('f')
    v/=np.sqrt(np.einsum('ijkl,ijkl->ijk',v,v))[:,:,:,None]
    if rev:v=v[:,::-1]
    ctx=np.stack([np.ones(len(t)),t.step/16,t.masks/16,np.log1p(t.bl.clip(lower=0))/6,p+q,abs(a-b)/16,t.a0==t.b0],axis=1)
    delta=np.c_[(p-q)*12,(a-b)/16,np.sign(a-b),a.eq(0)*1-b.eq(0)*1]
    scalar=(ctx[:,:,None]*delta[:,None,:]).reshape(len(t),-1)
    dv=v[:,0]-v[:,1]
    with np.load(D/f'axes_{mode}.npz') as u:
        w=u['w'];top=u['top']
    # Applying the H112 leader probe to both candidates cancels its intercept.
    proj=np.einsum('nli,lij->nlj',dv,w)
    order=proj[:,:,0];token=proj[:,:,1]
    def dot(i,j):return np.einsum('ij,ij->i',v[:,i,2],v[:,j,3]).astype(float)
    drift=np.c_[dot(1,1)-dot(0,0),dot(0,1)-dot(1,0)]
    picked=np.take_along_axis(dv,top[None],axis=2).reshape(len(t),-1)
    out=dict(A=dv.reshape(len(t),-1),B=order,C=token,D=np.c_[order,token],E=drift,F=picked,
             G=np.c_[order,token,drift,scalar],scalar=scalar,L8=dv[:,0])
    return {k:x.astype('f').astype(float) for k,x in out.items()}
def scale_design(k,x):
    if k in ['D','G']:
        cuts=[4] if k=='D' else [4,8,10]
        blocks=np.split(x,cuts,axis=1)
        return np.concatenate([np.full(b.shape[1],max(1e-12,np.sqrt((b*b).sum()/len(x)*len(blocks)))) for b in blocks])
    return np.full(x.shape[1],max(1e-12,np.sqrt((x*x).sum()/len(x))))
def splits(t):
    old=(t.origin=='H130').values
    for name,pick in [('all',np.ones(len(t),bool)),('h130',old),('onlyPure',t.kind.eq('Pure').values),('onlyMixed',t.kind.eq('Mixed').values)]:
        for fold in range(5):yield name,0,fold,pick&(t.fold.values!=fold),pick&(t.fold.values==fold)
    yield 'unseen',0,-1,old,~t.seen_task.values
    for seed in range(13201,13211):
        u=np.random.default_rng(seed).permutation(t.uid.unique())
        f=t.uid.map(dict(zip(u,np.arange(len(u))%5))).values
        for fold in range(5):yield 'repeat',seed,fold,f!=fold,f==fold
def run():
    t,raw=load();y=t.bound.to_numpy(float);pred=[];log=[]
    M=D/'models';M.mkdir(exist_ok=True)
    for src in sources:
        ft=features(t,raw,src)
        gram={k:ft[k]@ft[k].T for k in ['A','L8']}
        for plan,seed,f,train,test in splits(t):
            tr=np.where(train&((src=='both')|(t['mode'].values==src)))[0]
            te=np.where(test)[0]
            if not len(te):continue
            assert len(tr) and not set(t.uid.values[tr])&set(t.uid.values[te])
            tag=f'{plan}_{seed}_{src}_{f}'
            z=t.loc[te,['row','uid','mode','kind','origin','bound']].copy()
            z['plan']=plan;z['seed']=seed;z['fold']=f;z['source']=src;z['id']=tag
            z['route']=np.where(src=='both','pooled',np.where(z['mode']==src,'within','cross'))
            pars=dict(train=tr,test=te)
            for k,x in ft.items():
                if k in gram:
                    m=gram[k][np.ix_(tr,tr)]
                    lam=np.trace(m)/len(m)
                    m.flat[::len(m)+1]+=lam
                    alpha=solve(m,y[tr],assume_a='pos')
                    beta=x[tr].T@alpha
                    pars[k+'_rms']=np.sqrt(lam)
                else:
                    scale=scale_design(k,x[tr])
                    h=x[tr]/scale
                    beta=solve(h.T@h+np.eye(h.shape[1]),h.T@y[tr],assume_a='pos')/scale
                    pars[k+'_rms']=scale
                z[k]=x[te]@beta
                pars[k]=beta
            assert np.isfinite(z[models].values).all()
            np.savez_compressed(M/(tag+'.npz'),**pars)
            pred.append(z)
            log.append(dict(id=tag,plan=plan,seed=seed,source=src,fold=f,train=len(tr),tasks=t.uid.iloc[tr].nunique(),
                            known=int(np.count_nonzero(y[tr])),test=len(te),nmodels=len(models)))
        print(src,'bundles',len(log),flush=True)
    df=pd.concat(pred,ignore_index=True)
    assert not df.duplicated(['row','route','plan','seed']).any()
    ref=np.load(D/'h130_scores.npy')
    for i,route in enumerate(['within','cross']):
        z=df[(df.plan=='h130')&(df.route==route)].sort_values('row')
        err=abs(z[['scalar','L8','A']].values-ref[i]).max()
        print('H130',route,err);assert err<1e-6
    save(df,'scores.csv.gz');save(log,'fits.csv')
    (D/'runtime.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,dimensions={k:x.shape[1] for k,x in ft.items()}),indent=2))
    print(len(df),'rows',len(log)*len(models),'weights')
if __name__=='__main__':run()
