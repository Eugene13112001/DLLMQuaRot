import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from verify68 import *
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata,binomtest
from scipy.optimize import minimize
a=np.genfromtxt(O/'gate.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
t=np.genfromtxt(O/'tasks.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
u=a['uid'];y=a['flip'];q=a['mode']=='Q';length=a['block'];train=a['split']=='train'
rng=np.random.default_rng(68001)
def ci(v):
 v=np.array(v);return np.round([v.mean(),*np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])],5)
def paired(i,j,value=y,minn=1):
 return [value[i&(u==k)].mean()-value[j&(u==k)].mean() for k in sorted(set(u[i])&set(u[j])) if min(sum(i&(u==k)),sum(j&(u==k)))>=minn]
def test(i,j,value=y,mn=1):
 v=np.array(paired(i,j,value,mn));print('pairs',len(v),ci(v),'positive',sum(v>0),'neg',sum(v<0),'sign',round(binomtest(sum(v>0),sum(v!=0)).pvalue,5) if any(v!=0) else '-')
def auc(y,s):
 p=sum(y);n=len(y)-p
 return (rankdata(s)[y==1].sum()-p*(p+1)/2)/(n*p) if p*n else np.nan
for m,mask in [('Q',q),('K',~q)]:
 print(m,len(set(u[mask])),len(set(u[mask&train])))
 tt=t[t['mode']==m]
 print('checks passes extra ef',*[tt[k].sum() for k in ['checks','passes','extra','ef']])
 for key in ['flip','second','strict','tie','bftie']:
  print(key,a[key][mask].sum(),a[key][mask].mean())
 for key,v in [('time',np.digitize(length,[4096,8192,16384])),('gap',np.digitize(a['gap'],[1e-8,.005,.01,.015])),('hidden',np.digitize(a['nh'],[5,10,20]))]:
  for b in sorted(set(v[mask])):
   i=mask&(v==b);print(key,b,len(set(u[i])),i.sum(),round(y[i].mean(),4))
 print('later-early');test(mask&(length>=4096),mask&(length<4096),mn=10)
 print('ties-wide');test(mask&(a['tie']==1),mask&(a['gap']>=.01),mn=5)
 print('tie,second');i=mask&(a['tie']==1);print(i.sum(),a['second'][i].mean())
print('Q-K')
for name in ['flip','strict','tie']:
 print(name);test(q,~q,a[name])
print('other');test(q,~q,y-a['strict'])
print('by domain')
for ds in ['code','omni','math']:
 print(ds);test(q&(a['ds']==ds),~q&(a['ds']==ds))

base=['gap','tie','conf','nh','sep','position','other','third','logpos','ntop','entropy','entropy_delta','margin','margin_delta']
geom=list(a.dtype.names)[a.dtype.names.index('cos8'):]
X=np.column_stack([a[k] for k in base+geom]).astype(float);X[:,7]=np.minimum(X[:,7],.1)
assert np.isfinite(X).all()
def predict(tr,te,x):
 mu=x[tr].mean(0);sd=x[tr].std(0).clip(1e-6)
 xx=np.c_[np.ones(len(x)),np.clip((x-mu)/sd,-6,6)]
 z=xx[tr];v=y[tr]
 _,ix,cnt=np.unique(u[tr],return_inverse=True,return_counts=True)
 wt=1/cnt[ix];wt/=wt.mean()
 def fun(w):
  l=z@w
  return (np.logaddexp(0,l)-v*l)@wt+5*w[1:]@w[1:], z.T@((expit(l)-v)*wt)+10*np.r_[0,w[1:]]
 r=minimize(fun,np.zeros(z.shape[1]),method='L-BFGS-B',jac=True)
 assert r.success
 return expit(xx[te]@r.x)
out=[];preds=[]
for name,mask in [('Q',q),('K',~q)]:
 print(name,'raw geometry AUC',[(key,round(float(auc(y[mask],a[key][mask])),3)) for key in ['cos8','cos17','cos26','cos35','ddiff35']])
 for src,source in [('self',mask),('transfer',~mask)]:
  target=mask&train
  scores={}
  for family,x in [('gap',X[:,:1]),('native',X[:,:len(base)]),('geom',X[:,len(base):]),('all',X)]:
   pred=np.zeros(len(y))
   for k in sorted(set(u[target])):
    tr=source&train&(u!=k);te=target&(u==k)
    pred[te]=predict(tr,te,x)
   scores[family]=pred
   z=auc(y[target],pred[target]);brier=np.mean((pred[target]-y[target])**2)
   aa=[]
   for k in sorted(set(u[target])):
    te=target&(u==k);aa.append(auc(y[te],pred[te]))
   out.append(dict(target=name,source=src,features=family,n=sum(target),auc=z,macro_auc=np.nanmean(aa),brier=brier))
   print(src,family,round(float(z),4),round(float(np.nanmean(aa)),4),round(float(brier),5))
  dif=[]
  for k in sorted(set(u[target])):
   te=target&(u==k)
   dif.append(auc(y[te],scores['all'][te])-auc(y[te],scores['native'][te]))
  print('macro AUC diff',ci(np.array(dif)[np.isfinite(dif)]))
  for i in np.flatnonzero(target):
   preds.append(dict(uid=u[i],mode=name,source=src,ix=a['ix'][i],flip=y[i],**{k:v[i] for k,v in scores.items()}))
for file,rows in [('models',out),('predictions',preds)]:
 with (O/(file+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
