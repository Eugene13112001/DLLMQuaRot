"""Task-cluster inference adapted from H140."""
import os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
os.chdir(D)
L=[8,17,26,35]
def save(d,k):
 pd.DataFrame(d).to_csv(k,index=False,float_format='%.10g',lineterminator='\n',compression={'method':'gzip','mtime':0,'compresslevel':2} if k.endswith('gz') else None)
def holm(t):
 t['holm']=np.nan
 for _,g in t.dropna(subset=['p']).groupby('family'):
  s=g.p.sort_values()
  t.loc[s.index,'holm']=(s*np.arange(len(s),0,-1)).cummax().clip(upper=1)
 return t
def mean_test(x,rng):
 x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x)
 d=dict(tasks=n,mean=x.mean() if n else np.nan)
 if n<10:return d
 boots=x[rng.integers(n,size=(5000,n))].mean(1)
 lo,hi=np.quantile(boots,[.025,.975])
 x=x[x!=0];m=len(x)
 if m<=15:
  signs=1-2*((np.arange(2**m)[:,None]>>np.arange(m))&1)
  p=(np.abs(signs@x)>=abs(x.sum())-1e-12).mean()
 else:
  hits=0
  for _ in range(10):
   s=1.-2*rng.integers(2,size=(2000,m),dtype='int8')
   hits+=np.count_nonzero(abs(s@x)>=abs(x.sum())-1e-12)
  p=(hits+1)/20001
 return dict(**d,lo=lo,hi=hi,p=p)
