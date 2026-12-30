"""Score pre-choice inputs only. No BF16 teacher, later tokens or alternate forward pass."""
from pathlib import Path
import numpy as np,pandas as pd
def decode(raw):
    assert raw.ndim==4 and raw.shape[1:]==(2,4,4096)
    v=(raw.astype(np.uint32)<<16).view(np.float32) if raw.dtype==np.uint16 else raw.astype(np.float32)
    n=np.linalg.norm(v,axis=-1)
    if not (np.isfinite(n).all() and (n>0).all()):raise ValueError('invalid hidden vector')
    return v/n[...,None],np.log(n)
def predict(file,raw,pre,support=None):
    """raw [batch,2,4,4096] floats or BF16 words. Positive scores favor opening b first.
    pre: columns A,B,a_p0,b_p0,a0,b0,step,bl,masks. Optional support for J only.
    """
    t=pre
    v,n=decode(raw)
    cos=np.sum(v[:,0]*v[:,1],axis=2)
    dr=np.sum(v[:,:,1:]*v[:,:,:-1],axis=-1)
    h=np.c_[np.ones(len(t)),t.step/16,t.masks/16,np.log1p(np.maximum(t.bl,0))/6,t.a_p0+t.b_p0,np.abs(t.A-t.B)/16,t.a0==t.b0]
    dx=np.c_[12*(t.a_p0-t.b_p0),(t.A-t.B)/16,np.sign(t.A-t.B),t.A.eq(0).astype(int)-t.B.eq(0).astype(int)]
    def outer(a,b):return np.einsum('bi,bj->bij',a,b).reshape(len(t),-1)
    dv=v[:,0]-v[:,1]
    inputs={'A':outer(h,dx),'B':outer(np.c_[h,cos],np.c_[n[:,0]-n[:,1],dr[:,0]-dr[:,1]]),'G':dv.reshape(len(t),-1)}
    for j,k in enumerate('CDEF'):inputs[k]=dv[:,j]
    with np.load(file,allow_pickle=False) as m:
        if 'I' not in m:
            return pd.DataFrame({k:(inputs[k].astype(np.float32)/float(m[k+'_scale']))@m[k] for k in 'ACG'})
        inputs={k:a.astype(np.float32)/float(m[k+'_scale']) for k,a in inputs.items()}
        inputs['H']=np.column_stack([inputs[k] for k in 'ABG'])/np.sqrt(3)
        pred={k:a@m[k] for k,a in inputs.items()}
        def reaction(i):
            j=1-i
            z=np.c_[t.masks,t.step,np.log1p(np.maximum(t.bl,0)),[t.A,t.B][i],[t.A,t.B][j],[t.a_p0,t.b_p0][i],[t.a_p0,t.b_p0][j],t.a0==t.b0,cos,n[:,i],n[:,j],dr[:,i],dr[:,j]]
            z=np.clip((z-m['mu'])/m['sd'],-6,6)
            return np.c_[np.ones(len(t)),z,z*z,z[:,5,None]*z[:,8:],z[:,6,None]*z[:,8:]]@m['I']
        pred['I']=reaction(0)-reaction(1)
        if support is not None:
            va,vb=(v[:,i].reshape(len(t),-1)/2 for i in [0,1])
            a,b=(support[m['train'],i].reshape(len(m['train']),-1)/2 for i in [0,1])
            pred['J']=((1+(va@a.T+vb@b.T)/2)**2-(1+(va@b.T+vb@a.T)/2)**2)@m['J']
    return pd.DataFrame({k+suffix:y[:,i] for k,y in pred.items() for i,suffix in enumerate(['','_flip'])})
if __name__=='__main__':
    import sys
    d=Path(__file__).resolve().parent
    t=pd.read_csv(d/'dataset.csv.gz',usecols=['slot','A','B','a_p0','b_p0','a0','b0','step','bl','masks'])
    ix=int(sys.argv[1]) if len(sys.argv)>1 else 0
    file=d/'models'/('pooled_all_'+str(pd.read_csv(d/'dataset.csv.gz',usecols=['fold']).fold[ix])+'.npz')
    raw=np.load(d/'pairs_bf16.npy')[t.slot.astype(int)]
    print(predict(file,raw[ix:ix+1],t.iloc[ix:ix+1],decode(raw)[0]).to_string(index=False))
