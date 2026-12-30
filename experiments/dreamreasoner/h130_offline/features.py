"""H130 features and one-sided control from the frozen H129 pipeline."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json
from scipy.linalg import solve
D=Path(__file__).resolve().parent
def fold(u):return int(hashlib.sha256(('H125-1|'+u).encode()).hexdigest(),16)%5
def save(x,f):
    pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
def inputs():
    t=pd.read_csv(D/'dataset.csv.gz',low_memory=False)
    assert np.array_equal(t.row,np.arange(572)) and (t.fold==t.uid.map(fold)).all()
    raw=np.load(D/'pairs_bf16.npy',allow_pickle=False)[t.slot.astype(int).values]
    v=(raw.astype(np.uint32)<<16).view(np.float32)
    assert np.isfinite(v).all()
    n=np.sqrt(np.einsum('ijkl,ijkl->ijk',v,v))
    assert n.min()>0
    v/=n[:,:,:,None]
    norm=np.log(n)
    dr=np.einsum('ijkl,ijkl->ijk',v[:,:,1:],v[:,:,:-1])
    sim=np.einsum('ijk,ijk->ij',v[:,0],v[:,1])
    return t,v,norm,dr,sim
def make(t,v,norm,dr,sim):
    # All features are antisymmetric under exchange of the positions.
    ctx=np.stack([np.ones(len(t)),t.step/16,t.masks/16,np.log1p(t.bl.clip(lower=0))/6,(t.a_p0+t.b_p0),abs(t.A-t.B)/16,t.a0==t.b0],axis=1)
    delta=np.c_[(t.a_p0-t.b_p0)*12,(t.A-t.B)/16,(t.A-t.B).map(np.sign),t.A.eq(0)*1-t.B.eq(0)*1]
    scalar=(ctx[:,:,None]*delta[:,None,:]).reshape(len(t),-1)
    compact=np.c_[norm[:,0]-norm[:,1],dr[:,0]-dr[:,1]]
    summary=(np.c_[ctx,sim][:,:,None]*compact[:,None,:]).reshape(len(t),-1)
    dv=v[:,0]-v[:,1]
    ft={'A':scalar,'B':summary}
    for l,name in enumerate('CDEF'):ft[name]=dv[:,l,:]
    ft['G']=dv.reshape(len(t),-1)
    return ft
def auxiliary_features(t,norm,dr,sim,i):
    # i opened, j delayed
    j=1-i
    pos=[t.A,t.B];p=[t.a_p0,t.b_p0]
    return np.c_[t.masks,t.step,np.log1p(t.bl.clip(lower=0)),pos[i],pos[j],p[i],p[j],t.a0==t.b0,sim,norm[:,i],norm[:,j],dr[:,i],dr[:,j]]
def single_data():
    s=pd.read_csv(D/'single.csv.gz')
    s['fold']=s.uid.map(fold)
    cols=['masks','step','block','i','j','pi','pj','equal']+[f's{j}' for j in range(4)]+[f'n{i}{j}' for i in [0,1] for j in range(4)]+[f'd{i}{j}' for i in [0,1] for j in range(3)]
    a=s[cols].values.astype(float)
    a[:,2]=np.log1p(a[:,2].clip(min=0))
    return s,a
def auxdesign(a,mu,sd):
    z=((a-mu)/sd).clip(-6,6)
    return np.c_[np.ones(len(z)),z,z**2,z[:,5:6]*z[:,8:],z[:,6:7]*z[:,8:]]
