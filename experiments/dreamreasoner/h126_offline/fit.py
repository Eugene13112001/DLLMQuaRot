"""Primal ridge probes on every coordinate. Fit fold columns in parallel; no sample covariance shared."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='5',MKL_NUM_THREADS='5',OMP_NUM_THREADS='5')
from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,time,json
O=Path(__file__).resolve().parent
M=O/'models';M.mkdir(exist_ok=True)
C=O/'scratch'
L=[8,17,26,35]
def fold(u):return int(hashlib.sha256(('H125-1|'+u).encode()).hexdigest(),16)%5
def tab(group):
    name='leader' if group=='temporal' else group
    g=pd.read_csv(O/(name+'.csv.gz'),low_memory=False)
    if group=='temporal':g=g[g.lag.gt(0)]
    g=g.copy()
    g['sample']=g.index
    g['fold']=g.uid.map(fold)
    g['y']=g.delta if group=='answer' else g.revised
    return g.reset_index(drop=True)
def vec(file,ids):
    buf=np.memmap(C/(file+'.bf16'),dtype='<u2',mode='r').reshape(-1,4,4096)
    x=np.empty((len(ids),4,4096),np.float32)
    for i in range(0,len(ids),512):
        v=(buf[ids[i:i+512]].astype('uint32')<<16).view('float32')
        n=np.sqrt(np.einsum('ijk,ijk->ij',v,v))
        assert np.isfinite(n).all() and (n>0).all()
        x[i:i+len(v)]=v/n[:,:,None]
    return x
def scalars(d):
    # Fixed physical scales. All positions, probabilities and changes are pre-choice.
    x=np.column_stack([d.p*3,d.top*3,d.gap*15,d.masks/16,d.step/16,d.depth/5,d.pos/16,d['mean']*4,d['std']*6,
        d.oldp*3,d.dp*3,d.last_flip,d.changes/5,d.age/16,np.log1p(d.lag)/2,d.prevp.fillna(0)*3,d.lag_flip.fillna(0)])
    return np.ascontiguousarray(x,dtype='f')*.35
def designs(g,group):
    h=scalars(g)
    yield 'history',h
    a=vec('leader' if group=='temporal' else group,g['sample'].to_numpy())
    flat=a.reshape(len(g),-1)
    if group=='leader':
        for j,layer in enumerate(L):
            yield f'L{layer}',np.column_stack([h,a[:,j,:]])
    flat*=.5
    if group!='runner':yield 'raw',flat
    yield 'full',np.column_stack([h,flat])
    if group=='temporal':
        prev=vec('prev',g.previous.astype(int).to_numpy()).reshape(len(g),-1)
        prev*=.5
        yield 'time',np.column_stack([h,flat,flat-prev])
    if group=='answer' and g.has_B.all():
        b=vec('alternative',g['sample'].to_numpy()).reshape(len(g),-1)
        b*=.5
        yield 'pair',np.column_stack([h,flat,b])
        yield 'contrast',np.column_stack([h,flat-b])
def column_info(g,group):
    info=[];weights=[]
    for src in ['Q','K','joint']:
        for f in [0,1,2,3,4,5]:
            use=g.fold.ne(f)
            if src!='joint':use&=g['mode'].eq(src)
            if group=='answer':use&=g.aligned.eq(True)
            z=g[use]
            assert not set(z.uid)&set(g[g.fold.eq(f)].uid)
            w=np.zeros(len(g),dtype=np.float32)
            w[z.index]=1/z.groupby('uid').uid.transform('size').to_numpy()
            w*=len(z)/w.sum()
            weights.append(w)
            info.append(dict(train=src,held=f,n=len(z),tasks=z.uid.nunique()))
    return info,np.column_stack(weights)
def ridge(x,y,w,alpha,iters):
    # Intercept eliminated by independent training-weighted centering for each column.
    s=w.sum(0,dtype=np.float64)
    def center(v):
        return w*(v-((v*w).sum(0,dtype=np.float64)/s).astype('f'))
    rhs=x.T@center(y[:,None])
    v=np.zeros_like(rhs);r=rhs.copy();p=r.copy()
    def squared(t):return np.einsum('ij,ij->j',t,t,dtype='d')
    rr=squared(r);initial=rr.copy()
    for _ in range(iters):
        q=x.T@center(x@p)+alpha*p
        step=(rr/np.maximum(np.einsum('ij,ij->j',p,q,dtype='d'),1e-35)).astype('f')
        v+=p*step
        r-=q*step
        nr=squared(r)
        if np.max(nr/np.maximum(initial,1e-20))<1e-10:break
        p=r+p*(nr/np.maximum(rr,1.e-35)).astype('f')
        rr=nr
    z=x@v
    bias=((y[:,None]-z)*w).sum(0,dtype='d')/s
    assert np.isfinite(v).all()
    return v,bias,np.sqrt(nr/initial)
def main(group):
    start=time.monotonic()
    g=tab(group)
    info,w=column_info(g,group)
    meta=pd.DataFrame(info)
    print(group,len(g),flush=True)
    preds=[];models=[]
    for name,x in designs(g,group):
        file=M/f'{group}_{name}.npz'
        rows=meta.copy()
        alpha=4. if group=='answer' else 8.
        iters=48 if group!='runner' else 36
        if file.exists() and '--resume' in sys.argv:
            with np.load(file) as s:v,bias,err=s['weight'],s['intercept'],s['residual']
        else:
            v,bias,err=ridge(x,g.y.to_numpy('f'),w,alpha,iters)
            np.savez_compressed(file,weight=v,intercept=bias,residual=err,alpha=alpha,maxiter=iters,
                               train=meta.train.to_numpy(str),held=meta.held.to_numpy(),layers=L)
        rows['method']=name;rows['group']=group;rows['dim']=x.shape[1];rows['alpha']=alpha
        rows['residual']=err;rows['column']=np.arange(len(rows))
        rows['file']=file.name
        models.append(rows)
        z=x@v+bias
        for src in ['Q','K','joint']:
            ix=meta.index[meta.train.eq(src)].min()+g.fold.to_numpy()
            r=g[['sample','uid','mode','kind','fold','y']].copy()
            r['train']=src;r['route']='joint' if src=='joint' else np.where(r['mode']==src,'within','cross')
            r[name]=z[np.arange(len(g)),ix]
            if name=='history':preds.append(r)
            else:preds[['Q','K','joint'].index(src)][name]=r[name]
        print(group,name,x.shape,'relative residual',err.max().round(6),'elapsed',round(time.monotonic()-start,1),flush=True)
    pd.concat(preds).to_csv(O/f'{group}_oof.csv.gz',index=False,float_format='%.10g',compression={'method':'gzip','compresslevel':1})
    pd.concat(models).to_csv(O/f'{group}_models.csv',index=False)
if __name__=='__main__':
    for group in ('answer','temporal','leader','runner') if len(sys.argv)==1 else [s for s in sys.argv[1:] if not s.startswith('--')]:
        main(group)
