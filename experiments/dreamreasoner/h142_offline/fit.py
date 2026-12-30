"""Task-disjoint forecasts, CPU. Save all fold and full-data coefficients."""
import numpy as np,pandas as pd,os,json,hashlib,sys,platform,scipy
from scipy.special import expit
from scipy.optimize import minimize
from scipy.linalg import solve
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D)
seeds=[14201,14202,14203]
targets=['merge','early','final','durable']
def fold(uid,seed):return int(hashlib.sha256((str(seed)+'|'+str(uid)).encode()).hexdigest(),16)%5
def design():
 t=pd.read_csv('states.csv')
 x=pd.read_csv('features.csv.gz')
 assert np.array_equal(t.state,x.state)
 cols=json.loads(Path('input.json').read_text())['features']
 v=np.load('vectors.npy',allow_pickle=False)
 a=(v.astype(np.uint32)<<16).view('f')
 a/=np.linalg.norm(a,axis=3,keepdims=True)
 h=np.concatenate([(a[:,0]+a[:,1])*.5,abs(a[:,0]-a[:,1])],axis=1).reshape(len(v),-1)
 return t,x,cols,h
def logit(X,y,w):
 def obj(b):
  z=X@b[:-1]+b[-1]
  l=np.sum(w*(np.logaddexp(0,z)-y*z))+2*np.sum(b[:-1]**2)
  d=(expit(z)-y)*w
  return l,np.r_[X.T@d+4*b[:-1],d.sum()]
 u=minimize(obj,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-10))
 assert u.success,u.message
 return u.x
def apply(x,c,s):
 return np.clip((x-c)/s,-5,5)
def nonlinear(z,R,phase):
 return np.c_[z,np.cos(z@R+phase)*.6]
def run():
 t,x,cols,h=design()
 assert list(x.columns[1:-1])==cols and len(cols)==44
 hid=x.slot.to_numpy(int);hidden=hid>=0
 rng=np.random.default_rng(14200)
 R=rng.normal(size=(26,128))/np.sqrt(26)
 phase=rng.uniform(0,2*np.pi,128)
 X=x[cols].to_numpy(float)
 gr=h@h.T
 hidx=np.maximum(0,hid)
 modes=t['mode'].values
 W={'R':R,'phase':phase};pred=[];fits=[];splits=[]
 for seed in seeds:
  f=t.uid.map(lambda s:fold(s,seed)).values
  for i in range(len(t)):splits.append(dict(idx=i,uid=t.uid[i],seed=seed,fold=f[i]))
  for k in (list(range(5))+([-1] if seed==seeds[0] else [])):
   valid=f==k
   for src in ['Q','K','both']:
    train=(~valid)&((modes==src)|(src=='both'))
    assert not set(t.uid[train])&set(t.uid[valid])
    if k==-1:assert train.sum()==((modes==src)|(src=='both')).sum()
    name=f's{seed}_{k}_{src}'
    for goal in targets:
     good=(t.masks.values>2)|(goal=='final')
     for sub in ['all','hidden','Pure','Mixed']:
      if sub in ['Pure','Mixed'] and (seed!=seeds[0] or goal!='merge'):continue
      allowed={'all':np.ones(len(t),bool),'hidden':hidden,'Pure':t.kind.values=='Pure','Mixed':t.kind.values=='Mixed'}[sub]
      tr=np.flatnonzero(train & allowed & good)
      te=np.flatnonzero(valid & allowed)
      z=t.iloc[te][['idx','uid','mode','kind']].copy()
      tag=f'{name}_{goal}_{sub}'
      z['tag']=tag;z['src']=src;z['fold']=k;z['seed']=seed;z['target']=goal;z['subset']=sub
      z['route']=np.where(src=='both','pooled',np.where(z['mode']==src,'within','cross'))
      ys=t[goal].to_numpy(float)
      y=ys[tr];assert y.min()==0 and y.max()==1
      z['y']=ys[te]
      cnt=t.uid.iloc[tr].value_counts()
      w=t.uid.iloc[tr].map(cnt).values**(-.5)
      w=w/w.mean()
      maxcol=44 if sub=='hidden' else 26
      U=X[:,:maxcol]
      c=U[tr].mean(0);s=np.maximum(U[tr].std(0),.0001)
      Z=apply(U,c,s)
      W[tag+'_c']=c;W[tag+'_s']=s;W[tag+'_tr']=tr
      models={'all':['B','C','D'],'hidden':['C','E','F'],'Pure':['C'],'Mixed':['C']}[sub]
      z['prior']=np.average(y,weights=w)
      z['A']=X[te,0]
      for key in models:
       if key=='F':
        # Multivariate ridge in the dual. Store primal coefficients for deployment.
        g=Z[:,:26]/np.sqrt(26)
        q=hidx[tr];hh=h[q];mu=np.average(y,weights=w)
        G=gr[np.ix_(q,q)].astype(float)+g[tr]@g[tr].T+np.diag(2/w)
        aa=solve(G,y-mu,assume_a='pos')
        bb=np.r_[g[tr].T@aa,hh.T@aa,mu].astype('f')
        out=g[te]@bb[:26]+h[hidx[te]]@bb[26:-1]+bb[-1]
        z[key]=np.clip(out,.001,.999)
       else:
        mat={'B':Z[:,:11],'C':Z[:,:26],'E':Z}.get(key)
        if key=='D':mat=nonlinear(Z[:,:26],R,phase)
        bb=logit(mat[tr],y,w)
        z[key]=expit(mat[te]@bb[:-1]+bb[-1])
       W[tag+'_'+key]=bb
      if goal!='final':z.loc[~good[te],['prior','A']+models]=0.
      fits.append(dict(tag=tag,train=len(tr),train_tasks=len(cnt),positive=int(y.sum()),test=len(te),test_tasks=z.uid.nunique(),models=''.join(models),seed=seed,fold=k,src=src,subset=sub,target=goal))
      if len(z):pred.append(z)
   print(seed,k,len(fits),flush=True)
 np.savez_compressed('models.npz',**W)
 pp=pd.concat(pred,ignore_index=True)
 pp.to_csv('scores.csv.gz',index=False,float_format='%.13g')
 pd.DataFrame(splits).to_csv('splits.csv.gz',index=False)
 pd.DataFrame(fits).to_csv('fits.csv',index=False)
 Path('runtime.json').write_text(json.dumps(dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,seeds=seeds,targets=targets,folds=5,features=cols),indent=2))
 print(len(pp),sum(len(d['models']) for d in fits),'weights')
if __name__=='__main__':run()
