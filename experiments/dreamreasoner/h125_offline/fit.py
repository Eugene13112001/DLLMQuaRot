"""Grouped CPU inference. Only pre-decision predictors. Final-answer models are exploratory."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import numpy as np,pandas as pd,hashlib,sys,json,platform,scipy
from scipy.special import expit
from scipy.optimize import minimize
O=Path(__file__).resolve().parent
M=O/'models'
layers=[8,17,26,35]
base='p top gap masks rank step depth pos mean std oldp dp last_flip changes age lag prevp lag_flip'.split()
current=[f'norm{i}' for i in layers]
motion=[f'{k}{i}' for k in ('drift','dn','absdn') for i in layers]
features=dict(confidence=['p'],history=base,static=base+current,dynamic=base+current+motion,
              motion=base+motion,drift=[f'drift{i}' for i in layers])
for i in layers:features[f'L{i}']=base+current+[f'{k}{i}' for k in ('drift','dn','absdn')]
def fold(u):return int(hashlib.sha256(('H125-1|'+u).encode()).hexdigest(),16)%5
def load():
    t=pd.read_csv(O/'temporal.csv.gz',low_memory=False)
    t=t[t.actual].copy()
    a=pd.read_csv(O/'outcomes.csv.gz',low_memory=False)
    a=a[a.valid].sort_values(['primary','clean','id'],ascending=[False,False,True]).drop_duplicates('fid').copy()
    a['point']=a['id'].astype(int)
    a['pos']=a.A
    a['adjacent']=a.lag.eq(1)
    a['joint_high']=a.joint_high.eq(True)
    return t,a
def matrix(d,m):
    x=d[list(m['cols'])].to_numpy(float)
    return np.clip((x-m['mu'])/m['sd'],-5,5)
def infer(d,m):
    x=matrix(d,m)
    s=x@m['w']+m['c']
    return s if int(m['regression']) else expit(s)
def fit(d,target,name):
    cols=features[name]
    x=d[cols].to_numpy(float)
    y=d[target].to_numpy(float)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    wt=1/d.groupby('uid').point.transform('size').to_numpy(float)
    wt/=wt.sum()
    mu=wt@x
    sd=np.sqrt(wt@((x-mu)**2))
    m=dict(cols=np.array(cols),mu=mu,sd=np.maximum(sd,1.e-6),train_uid=np.array(sorted(set(d.uid))),ids=d.point.to_numpy(int),regression=int(target=='delta'))
    x=matrix(d,m)
    if target=='delta':
        xx=np.column_stack([x,np.ones(len(x))])
        v=np.linalg.solve((xx.T*wt)@xx+np.diag([1.]*len(cols)+[0.]),xx.T@(wt*y))
    else:
        def loss(v):
            z=x@v[:-1]+v[-1]
            res=wt*(expit(z)-y)
            return wt@(np.logaddexp(0,z)-y*z)+.005*(v[:-1]@v[:-1]),np.r_[x.T@res+.01*v[:-1],res.sum()]
        sol=minimize(loss,np.zeros(len(cols)+1),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-10,gtol=1.e-6,maxiter=180))
        assert sol.success
        v=sol.x
    m.update(w=v[:-1],c=v[-1])
    return m
def main():
    M.mkdir(exist_ok=True)
    t,a=load()
    records=[];out=[]
    for group,target in [('leader','revised'),('leader','next_change'),('runner','revised'),('other','revised'),('answer','delta')]:
        ts=a if group=='answer' else t[t.role.eq(group)]
        ts=ts.reset_index(drop=True).copy()
        ts['fold']=ts.uid.map(fold)
        defs=list(features) if group=='leader' and target=='revised' else ['history','static','dynamic']
        ix=['point','uid','mode','kind','fold']
        for f in [0,1,2,3,4,'final']:
            for src in ['Q','K','joint']:
                if src=='joint' and group not in ('answer','leader'):continue
                train=ts[ts.fold.ne(f)]
                if src!='joint':train=train[train['mode'].eq(src)]
                test=ts[ts.fold.eq(f)]
                assert not set(train.uid)&set(test.uid)
                res=test[ix].copy()
                res['group']=group;res['target']=target;res['train']=src
                res['route']='joint' if src=='joint' else np.where(res['mode']==src,'within','cross')
                for name in defs:
                    mid=f'{group}_{target}_{src}_{f}_{name}'
                    path=M/(mid+'.npz')
                    m=fit(train,target,name)
                    np.savez_compressed(path,**m)
                    if len(test):res[name]=infer(test,m)
                    records.append(dict(model=mid,group=group,target=target,method=name,train=src,fold=f,rows=len(train),tasks=train.uid.nunique(),tested=len(test),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if len(test):out.append(res)
        print(group,target,len(ts),len(records),flush=True)
    v=pd.concat(out,ignore_index=True)
    assert not v.duplicated(['group','target','route','point']).any()
    v.to_csv(O/'predictions.csv.gz',index=False,compression={'method':'gzip','compresslevel':1},float_format='%.10g')
    pd.DataFrame(records).to_csv(O/'models.csv',index=False)
    (O/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
if __name__=='__main__':main()
