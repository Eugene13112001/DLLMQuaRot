from common import *
from scipy.stats import rankdata,norm
from functools import lru_cache
def adjust(a,family):
 def holm(p):
  x=p.fillna(1).to_numpy();i=x.argsort()
  return pd.Series(np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)))[np.argsort(i)],index=p.index).where(p.notna())
 a['holm']=a.groupby(family).p.transform(holm)
 return a
def auc(y,x):
 y=np.asarray(y,bool);x=np.asarray(x);a=y.sum();b=len(y)-a
 if min(a,b)<1:return np.nan,np.zeros(len(y))
 r=rankdata(x)
 s=(r[y]-rankdata(x[y]))/b;t=1-(r[~y]-rankdata(x[~y]))/a
 v=np.empty(len(y));v[y]=(s-s.mean())/a;v[~y]=(t-t.mean())/b
 return s.mean(),v
def contrast(g,delta,h):
 x=np.bincount(g,weights=h);n=len(x)
 if n<2 or not np.isfinite(delta):return {}
 se=np.linalg.norm(x)*np.sqrt(n/(n-1))
 return dict(delta=delta,lo=delta-1.96*se,hi=delta+1.96*se,p=2*norm.sf(abs(delta)/se) if se>1e-12 else 1)
@lru_cache(maxsize=5000)
def exact(v):
 cnt=Counter({0:1})
 for val in v:
  z=Counter()
  for k,w in cnt.items():z[k+val]+=w;z[k-val]+=w
  cnt=z
 return sum(w for k,w in cnt.items() if abs(k)>=abs(sum(v)))/sum(cnt.values())
def sign(ids,y):
 y=np.asarray(y);mask=np.isfinite(y);y=y[mask]
 if not len(y):return dict(n=0)
 g,_=pd.factorize(np.asarray(ids)[mask])
 x=np.bincount(g,weights=y)
 assert np.all(x==x.astype(int))
 return dict(n=len(y),tasks=len(x),active=int((x!=0).sum()),plus=int((y>0).sum()),minus=int((y<0).sum()),net=int(y.sum()),p=exact(tuple(sorted(x[x!=0].astype(int).tolist()))))
