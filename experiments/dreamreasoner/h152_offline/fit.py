"""Fixed model specs. Per-task grouped folds are inherited from H142."""
from prepare import *
import scipy, platform
from scipy.special import expit
from scipy.optimize import minimize
def logit(X,y,w):
 # H142 objective, L2 strength 1/C = 20, unpenalized intercept.
 def obj(b):
  z=X@b[:-1]+b[-1]
  l=np.sum(w*(np.logaddexp(0,z)-y*z))+10*np.sum(b[:-1]**2)
  d=(expit(z)-y)*w
  return l,np.r_[X.T@d+20*b[:-1],d.sum()]
 u=minimize(obj,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-10))
 assert u.success,u.message
 return u.x
def run():
 s=pd.read_csv('states.csv.gz')
 f=pd.read_csv('features.csv.gz')
 # Shared pre-decision feature matrix. No BF16 values or outcome conditioning in scores.
 z=f.to_numpy()
 labels=dict(direction=s.target,any_change=s.a_changed|s.b_changed,
             asymmetric=s.target.abs(),mutual=s.a_changed&s.b_changed,third=s.third,answer=s.delta)
 if (D.parent/'h142_offline/vectors.npy').is_file():
  raw=np.load(src(142,'vectors.npy'),allow_pickle=False)
  a=(raw.astype('uint32')<<16).view('float32')
  a/=np.linalg.norm(a,axis=-1,keepdims=True)
  h=a[:,1]-a[:,0]
  h/=np.maximum(1e-8,np.linalg.norm(h,axis=-1,keepdims=True))
  h=h.reshape(len(h),-1)/2
  kernel=h@h.T
  assert len(h)==841 and np.array_equal(np.sort(s.slot[s.slot>=0]),np.arange(841))
  np.save('kernel.npy',kernel,allow_pickle=False)
 else:
  kernel=np.load('kernel.npy',allow_pickle=False)
  assert kernel.shape==(841,841)
  hashes.update(json.loads(Path('environment.json').read_text())['hashes'])
 Path('environment.json').write_text(json.dumps(dict(hashes=hashes,python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),indent=2))
 models={};runs=[];pred=s[['idx','state','uid','mode','kind','conflict','target','delta']].copy()
 for target,label in labels.items():
  y=label.to_numpy()
  use=~np.isnan(y)
  if target in ('direction','answer'):use&=y!=0
  for method in (['context','confidence','context_matched','hidden'] if target=='direction' else ['context']):
   visible=s.slot.ge(0).to_numpy() if method in ('context_matched','hidden') else np.ones(len(s),bool)
   for route in ['transfer','pooled']:
    name='_'.join([target,method,route])
    scores=[]
    for seed in ['14201','14202','14203']:
     score=np.full(len(s),np.nan)
     for mode in 'QK':
      q=s['mode'].eq(mode).to_numpy()
      for fold in sorted(s[seed].unique()):
       test=(s[seed]==fold).to_numpy()
       j=np.flatnonzero(test&q&visible)
       # All observed pairs can be scored, only actual Q-vs-BF disagreements used in training.
       i=np.flatnonzero((~test)&visible&use&s.conflict.to_numpy()&((~q) if route=='transfer' else True))
       assert set(s.uid.iloc[i]).isdisjoint(s.uid.iloc[j])
       if route=='transfer':assert not q[i].any()
       assert len(np.unique(y[i]))==2
       key=f'{name}_{seed}_{mode}_{fold}'
       w=1/s.uid.iloc[i].map(s.uid.iloc[i].value_counts()).to_numpy()
       w=w/w.mean()
       models[key+'_i']=i
       models[key+'_j']=j
       if method=='hidden':
        # Kernel ridge on signed layerwise differences; no learned preprocessing.
        slot=s.slot.to_numpy()
        u=slot[i];v=slot[j]
        coeff=np.linalg.solve(kernel[np.ix_(u,u)]+np.diag(1/w),y[i])
        score[j]=kernel[np.ix_(v,u)]@coeff
        models[key+'_dual']=coeff
       else:
        x=z[:,:3] if method=='confidence' else z
        m=x[i].mean(0);sd=x[i].std(0);sd[sd<1e-8]=1
        train=((x[i]-m)/sd).clip(-5,5)
        beta=logit(train,(y[i]>0).astype(float),w)
        score[j]=((x[j]-m)/sd).clip(-5,5)@beta[:-1]+beta[-1]
        models[key+'_linear']=np.vstack([m,sd,beta[:-1]])
        models[key+'_bias']=beta[-1]
       runs.append(dict(key=key,target=target,method=method,route=route,mode=mode,seed=seed,fold=fold,
                  train=len(i),tasks=s.uid.iloc[i].nunique(),test=len(j)))
     assert np.array_equal(np.isfinite(score),visible)
     scores.append(score)
     pred[name+'_'+seed]=score
    pred[name]=np.mean(scores,axis=0)
 save(pred,'predictions.csv.gz')
 save(runs,'fits.csv')
 np.savez_compressed('models.npz',**models)
 print('fits',len(runs))
if __name__=='__main__':run()
