from pathlib import Path
import numpy as np,csv,json
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
O=Path(__file__).resolve().parent
a=np.genfromtxt(O/'events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];train=a['split']=='train';g=a['group']=='gate';L=a['label'];M=a['mode']
fold=np.array([json.loads((O/'folds.json').read_text())[s] for s in u])
def save(n,rows):
 with (O/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def auc(y,v):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return float((rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
b=np.minimum(a['margin'],a['margin_b'])
rng=np.random.default_rng(692)
params={};diag=[];ab=[];ac=[];pred=[]
aux=np.column_stack([a[k] for k in a.dtype.names[a.dtype.names.index('gap'):]]).astype(float);aux[:,6]=np.minimum(aux[:,6],.1)
for m in ['Q','K']:
 mask=g&(M==m)
 for i,(l,r) in enumerate([(0,.02),(.02,.05),(.05,.1),(.1,.2),(.2,2)]):
  sel=mask&(b>=l)&(b<r)
  diag.append(dict(mode=m,lo=l,hi=r,n=sum(sel),mixed=sum(sel&(L=='mixed')),pure=sum(sel&(L=='pure')),stable=sum(sel&(L=='stable'))))
 for label in ['pure','mixed']:
  for key,feat in [('token_gap',-b),('position_gap',-a['gap'])]:
   scores=np.array([auc(L[z]==label,feat[z]) for k in sorted(set(u[mask&train])) for z in [mask&train&(u==k)]])
   scores=scores[np.isfinite(scores)]
   lo,hi=np.percentile(rng.choice(scores,(10000,len(scores))).mean(1),[2.5,97.5])
   ab.append(dict(mode=m,label=label,feature=key,n=len(scores),macro=scores.mean(),lo=lo,hi=hi))
 for s in ['Q','K','both']:
  pp=np.zeros(len(a))
  for k in range(6):
   tr=g&train&(fold!=k)&((M==s)|(s=='both'))&((L=='stable')|(a['second']==1))
   te=mask&(fold==k)
   assert not set(u[tr])&set(u[te])
   A=aux[tr];B=aux[te];mu=A.mean(0);sd=A.std(0).clip(1e-6)
   A=np.c_[np.ones(len(A)),np.clip((A-mu)/sd,-6,6)];B=np.c_[np.ones(len(B)),np.clip((B-mu)/sd,-6,6)]
   _,ix,c=np.unique(u[tr],return_inverse=True,return_counts=True)
   wt=1/c[ix];wt/=wt.mean();y=a['second'][tr]
   def fn(w):
    z=A@w
    return ((np.logaddexp(0,z)-y*z)@wt+15*w[1:]@w[1:],A.T@((expit(z)-y)*wt)+np.r_[0,30*w[1:]])
   opt=minimize(fn,np.zeros(A.shape[1]),method='L-BFGS-B',jac=True)
   assert opt.success;params[f"{s}_{k}"]=np.r_[mu,sd,opt.x];pp[te]=expit(B@opt.x)
  for ix in np.flatnonzero(mask):pred.append(dict(source=s,target=m,event=ix,p=pp[ix],fold=fold[ix]))
  for split,j in [('oof',train),('val',~train)]:
   test=mask&j;swap=test&(pp>.5);delta=swap*(a['second']-(L=='stable'))
   v=[delta[test&(u==i)].mean() for i in sorted(set(u[test]))]
   lo,hi=np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])
   ac.append(dict(source=s,target=m,split=split,n=sum(test),swaps=sum(swap),fixed=sum(delta>0),lost=sum(delta<0),net=sum(delta),macro_pp=100*np.mean(v),lo=100*lo,hi=100*hi))
save('margin_bins.csv',diag);save('single_features.csv',ab);save('switch.csv',ac);save('switch_predictions.csv',pred)
np.savez(O/'switch_models.npz',**params)
