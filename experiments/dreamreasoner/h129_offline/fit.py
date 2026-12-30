"""H129. Rank the original candidates without observing either next step."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json
from scipy.linalg import solve
D=Path('out/h129_offline')
M=D/'models'
def fold(u):return int(hashlib.sha256(('H125-1|'+u).encode()).hexdigest(),16)%5
def save(x,f):
    pd.DataFrame(x).to_csv(D/f,index=False,lineterminator='\n',float_format='%.12g',compression={'method':'gzip','mtime':0} if f.endswith('.gz') else None)
def inputs():
    t=pd.read_csv(D/'bilateral.csv.gz',low_memory=False).copy()
    t['hist']=t.source.eq('historical')
    t['graded']=t.delta.notna()
    t=t.sort_values(['hist','primary','aligned','exact','graded','clean','id'],ascending=[False]*6+[True])
    t=t.drop_duplicates(['state','A','B']).sort_values('id').reset_index(drop=True).copy()
    t['fold']=t.uid.map(fold)
    t['top2']=t.rank_a.eq(0)&t.rank_b.eq(1)
    t['row']=t.index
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
def pair_kernel(v):
    # Odd part of a second-degree kernel over ordered pairs.
    a,b=(v[:,i].reshape(len(v),-1)/2 for i in [0,1])
    direct=(a@a.T+b@b.T)/2
    swap=a@b.T
    reverse=(swap+swap.T)/2
    return ((1+direct)**2-(1+reverse)**2).astype(float)
def run():
    M.mkdir(exist_ok=True)
    t,v,norm,dr,sim=inputs()
    s,aux=single_data()
    a0=auxiliary_features(t,norm,dr,sim,0)
    a1=auxiliary_features(t,norm,dr,sim,1)
    y=t[['bound','immediate']].to_numpy(dtype=float)
    ft=make(t,v,norm,dr,sim)
    jk=pair_kernel(v)
    pred=[];logs=[]
    print('training',len(t),'bilateral',len(s),'one-sided',flush=True)
    # Opposite-quantizer and pooled models use exactly the same task holdout.
    plans=[]
    for route in ['within','cross','pooled']:
        for q in (['all'] if route=='pooled' else ['Q','K']):
            use=q if route=='within' else ('Q' if q=='K' else 'K') if route=='cross' else 'all'
            for f in range(5):plans.append((route,q,use,f))
    for route,q,use,f in plans:
        tr=(t.fold!=f)&((use=='all')|(t['mode']==use))
        te=(t.fold==f)&((q=='all')|(t['mode']==q))
        sa=(s.fold!=f)&((use=='all')|(s['mode']==use))
        assert not set(t.uid[te])&(set(t.uid[tr])|set(s.uid[sa]))
        if not te.any():continue
        model_id=f'{route}_{q}_{f}'
        record={'train':np.flatnonzero(tr),'test':np.flatnonzero(te)}
        result=t.loc[te,['row','id','uid','mode','kind','fold']].copy()
        result['route']=route;result['model_id']=model_id
        sims={}
        for name,xx in ft.items():
            xx=xx.astype('float32')
            scale=float(np.sqrt((xx[tr]**2).sum()/tr.sum()))
            z=xx/scale
            sims[name]=z
            record[name+'_scale']=scale
        sims['H']=np.hstack([sims[nm]/np.sqrt(3) for nm in ['A','B','G']])
        for name,xx in sims.items():
            # Ridge loss ||Y-Xw||^2 + ||w||^2, no intercept, fixed penalty.
            u=xx[tr].astype(float)
            if u.shape[1]>len(u):
                w=u.T@solve(u@u.T+np.eye(len(u)),y[tr],assume_a='pos')
            else:w=solve(u.T@u+np.eye(u.shape[1]),u.T@y[tr],assume_a='pos')
            record[name]=w.astype(np.float32)
            scores=xx[te]@record[name]
            result[name]=scores[:,0];result[name+'_flip']=scores[:,1]
        record['J_scale']=jk[tr][:,tr].diagonal().mean()
        record['J']=solve(jk[tr][:,tr]+np.eye(tr.sum())*record['J_scale'],y[tr],assume_a='pos')
        jval=jk[te][:,tr]@record['J']
        result['J']=jval[:,0];result['J_flip']=jval[:,1]
        mu=aux[sa].mean(0);sd=aux[sa].std(0).clip(min=1e-8)
        m=auxdesign(aux[sa],mu,sd)
        w=solve(m.T@m+np.eye(m.shape[1])*100,m.T@s.loc[sa,['loss','changed']].values,assume_a='pos')
        record.update(mu=mu,sd=sd,I=w)
        val=(auxdesign(a0[te],mu,sd)-auxdesign(a1[te],mu,sd))@w
        result['I']=val[:,0];result['I_flip']=val[:,1]
        # Prior H127 proxy is recorded as a separate comparator, never a feature.
        result['old_proxy']=t.loc[te,'side_score']
        np.savez_compressed(M/(model_id+'.npz'),**record)
        pred.append(result)
        logs.append(dict(model=model_id,route=route,fit=use,test=q,fold=f,train=tr.sum(),test_n=te.sum(),single=sa.sum(),train_tasks=t.uid[tr].nunique(),test_tasks=t.uid[te].nunique()))
        print(model_id,tr.sum(),te.sum(),sa.sum(),flush=True)
    save(t,'dataset.csv.gz');save(pd.concat(pred),'predictions.csv.gz');save(logs,'models.csv')
if __name__=='__main__':run()
