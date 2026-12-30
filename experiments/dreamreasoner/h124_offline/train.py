"""CPU, fixed specifications. Run from a directory containing pairs.csv.gz and blind.csv."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json, hashlib, platform
import numpy as np
import pandas as pd
import scipy
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize

O=Path(__file__).resolve().parent
M=O/'models'
F='depth masks step sep signed mean gap top std rankB same_token last0 changes0 unique0 dp0 span0 last1 changes1 unique1 dp1 span1 hist0 hist1 hist2 hist3 hist4'.split()
H=[f'H_{k}{i}' for k in ['cos','logA','logB','nd','ad','bd','diff','cross'] for i in [8,17,26,35] if i>8 or k in ['cos','logA','logB','nd']]
spec={'instant':F[:11],'history':F,'neural':F,'hidden':F+H}
def xform(g,m):
    x=g[list(m['cols'])].to_numpy(float)
    return np.clip((x-m['mu'])/m['sd'],-5,5)

def infer(g,m):
    x=xform(g,m)
    if 'a' in m: x=np.tanh(x@m['a']+m['b'])
    p=softmax(x@m['w']+m['c'],axis=1)
    return np.column_stack([p,p[:,2]-p[:,0]])

def fit(g,name):
    # Every task has the same total weight, every distinct fork inside a task likewise.
    cols=spec[name]
    counts=g.groupby('fid').id.transform('size')*g.groupby('uid').fid.transform('nunique')
    w=1/counts.to_numpy(float)
    w/=w.sum()
    x=g[cols].to_numpy(float)
    y=np.eye(3)[g.delta.to_numpy(int)+1]
    mu=w@x
    m=dict(cols=np.array(cols),mu=mu,sd=np.maximum(1e-5,np.sqrt(w@((x-mu)**2))))
    x=xform(g,m)
    size=x.shape[1]
    penalty=0.05
    if name!='neural':
        def loss(u):
            theta=u.reshape(size+1,3)
            z=x@theta[:-1]+theta[-1]
            err=(softmax(z,axis=1)-y)*w[:,None]
            grad=np.vstack([x.T@err+penalty*theta[:-1],err.sum(0)])
            return -w@(y*log_softmax(z,axis=1)).sum(1)+penalty/2*np.sum(theta[:-1]**2),grad.ravel()
        sol=minimize(loss,np.zeros((size+1)*3),method='L-BFGS-B',jac=True,
                     options=dict(ftol=1.e-12,gtol=1.e-7,maxiter=300))
        assert sol.success,sol.message
        th=sol.x.reshape(-1,3)
        m.update(w=th[:-1],c=th[-1])
    else:
        rng=np.random.default_rng(12401)
        v=[rng.normal(size=(size,12))/np.sqrt(size),np.zeros(12),
           rng.normal(size=(12,3))/np.sqrt(12),np.zeros(3)]
        f=[np.zeros_like(u) for u in v]
        s=[u.copy() for u in f]
        for t in range(1,81):
            a,b,W,c=v
            h=np.tanh(x@a+b)
            e=(softmax(h@W+c,axis=1)-y)*w[:,None]
            dh=(e@W.T)*(1-h*h)
            for i,grad in enumerate([x.T@dh+0.01*a,dh.sum(0),h.T@e+0.01*W,e.sum(0)]):
                f[i]=.9*f[i]+.1*grad
                s[i]=.999*s[i]+.001*grad**2
                v[i]-=.015*(f[i]/(1-.9**t))/(np.sqrt(s[i]/(1-.999**t))+1e-8)
        m.update(a=a,b=b,w=W,c=c)
    z=infer(g,m)[:,3]
    m.update(cut=np.quantile(z,.70),train_ids=g.id.to_numpy(),train_uids=np.array(sorted(g.uid.unique())))
    return m

def main():
    M.mkdir(exist_ok=True)
    d=pd.read_csv(O/'pairs.csv.gz',low_memory=False)
    b=pd.read_csv(O/'blind.csv')
    tr=d[d.source.eq('historical')&d.delta.notna()]
    assert len(tr)==2448 and tr.fid.nunique()==1333 and tr.local_leader_A.all()
    hold=d[d.source.eq('H123A')]
    assert not set(b.uid)&set(d.uid)
    def fold(uid):
        return int(hashlib.sha256(('H124-v1|'+uid).encode()).hexdigest(),16)%5
    splits={u:fold(u) for u in d.uid.unique()}
    pd.DataFrame(sorted(splits.items()),columns=['uid','fold']).to_csv(O/'folds.csv',index=False)
    records=[]
    preds=[]
    for f in [0,1,2,3,4,'held26','final']:
        if f=='held26':
            train=tr[~tr.uid.isin(hold.uid)]
            test=hold
        elif f=='final':
            train=tr
            test=b.assign(id=-1-np.arange(len(b)),source='H123B',hh=0)
        else:
            train=tr[tr.uid.map(splits).ne(f)]
            test=d[d.uid.map(splits).eq(f)]
        assert not set(train.uid)&set(test.uid)
        for src in ['Q','K','joint']:
            x=train if src=='joint' else train[train['mode'].eq(src)]
            for name in spec:
                g=x if name!='hidden' else x[x.hh.eq(1)]
                use=test if name!='hidden' else test[test.hh.eq(1)]
                mid=f'{f}_{src}_{name}'
                m=fit(g,name)
                path=M/(mid+'.npz')
                np.savez_compressed(path,**m)
                records.append(dict(model=mid,split=f,train=src,method=name,n=len(g),tasks=g.uid.nunique(),
                    forks=g.fid.nunique(),gain=(g.delta==1).sum(),harm=(g.delta==-1).sum(),
                    cut=m['cut'],tested=len(use),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if not len(use): continue
                with np.load(path,allow_pickle=False) as saved:
                    p=infer(use,dict(saved))
                    assert np.allclose(p,infer(use,m),atol=1e-12,rtol=0) and np.isfinite(p).all()
                out=use['id source uid fid mode kind'.split()].copy()
                out['model']=mid
                out['method']=name
                out['split']=str(f)
                out['route']='joint' if src=='joint' else np.where(out['mode']==src,'within','cross')
                out[['p_loss','p_tie','p_gain','score']]=p
                out['delay']=p[:,3]>0
                out['select30']=(p[:,3]>0)&(p[:,3]>=m['cut'])
                preds.append(out)
        print(f,'train',len(train),'test',len(test),'models',len(records),flush=True)
    pd.DataFrame(records).to_csv(O/'models.csv',index=False)
    v=pd.concat(preds,ignore_index=True)
    assert not v.duplicated(['id','method','split','route']).any()
    assert len(v[(v.split=='final')])==192*9
    v[v.split.ne('final')].to_csv(O/'predictions.csv.gz',index=False)
    b.merge(v[v.split.eq('final')],on=['uid','mode','fid','kind'],validate='1:m').to_csv(O/'H123B_frozen.csv',index=False)
    (O/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,
        numpy=np.__version__,pandas=pd.__version__,seed=12401),indent=2))
if __name__=='__main__': main()
