import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,csv,json
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from pathlib import Path
from extract import save
def read(n):return list(csv.DictReader(open(n+'.csv')))
def col(k,d=float):return np.array([r[k] for r in R],dtype=d)
def auc(y,v):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def fit(x,y,u):
 mu=x.mean(0);sd=x.std(0).clip(1e-6);b=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-5,5)]
 _,j,c=np.unique(u,return_counts=True,return_inverse=True)
 w=1/c[j];w/=w.mean()
 def obj(v):
  z=b@v
  return ((np.logaddexp(0,z)-y*z)@w+15*v[1:]@v[1:],b.T@((expit(z)-y)*w)+np.r_[0,30*v[1:]])
 r=minimize(obj,np.zeros(b.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':250})
 assert r.success
 return np.r_[mu,sd,r.x]
def predict(m,x):
 d=x.shape[1];b=np.c_[np.ones(len(x)),((x-m[:d])/m[d:d*2]).clip(-5,5)]
 return expit(b@m[2*d:])
def ci(a):
 return np.percentile(np.random.default_rng(7702).choice(a,(2000,len(a))).mean(1),[2.5,97.5]) if len(a) else (np.nan,np.nan)
