import pandas as pd,numpy as np
from scipy.stats import t as student
def save(x,k):pd.DataFrame(x).to_csv(k,index=False,float_format='%.10g',compression={'method':'gzip','mtime':0} if k.endswith('gz') else None)
def holm(v):
 p=np.asarray(v);o=np.argsort(p)
 return np.minimum(1,np.maximum.accumulate(p[o]*np.arange(len(p),0,-1)))[np.argsort(o)]
# OLS, clustered sandwich on independent tasks. Optional diagnostic within-trajectory centering.
def fit(X,Y,ids,within=False,weight=None):
 X=np.asarray(X,float);Y=np.asarray(Y,float);gi,groups=pd.factorize(ids);N=len(groups)
 if within:
    X=X-pd.DataFrame(X).groupby(gi).transform('mean').values
    Y=Y-pd.DataFrame(Y).groupby(gi).transform('mean').values
 w=np.ones(len(X)) if weight is None else np.asarray(weight)
 inv=np.linalg.pinv(X.T@(w[:,None]*X),rcond=1e-11)
 L=(inv@X.T)*w;coef=L@Y
 err=Y-X@coef
 se=np.empty_like(coef)
 for j in range(Y.shape[1]):
    v=pd.DataFrame(L.T*err[:,j,None]).groupby(gi).sum().values
    se[:,j]=np.sqrt((v*v).sum(axis=0)*N/(N-1))
 return coef,se,N
def cell(co,se,N):
    t=student.ppf(.975,N-1)
    return dict(beta=co,se=se,lo=co-t*se,hi=co+t*se,p=2*student.sf(abs(co/se),N-1) if se>1e-11 else 1.)
