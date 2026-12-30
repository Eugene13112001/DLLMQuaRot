from common import *
from scipy.stats import rankdata
s=subsets(panel())
def fold(uid):
 return int(hashlib.sha256(('14503/'+uid).encode()).hexdigest()[:10],16)%5
def auc(y,p):
 i=y!=0
 pos=y[i]>0;n=pos.sum();m=len(pos)-n
 if m*n==0:return np.nan
 return (rankdata(p[i])[pos].sum()-n*(n+1)/2)/(n*m)
def fit(X,y,w):
 w=w/w.sum();mu=w@X;std=np.sqrt(w@(X-mu)**2)
 std[std<1e-8]=1
 z=(X-mu)/std
 b=np.linalg.solve((z.T*w)@z+.1*np.eye(X.shape[1]),z.T@(w*y))
 return np.r_[w@y-mu@(b/std),b/std]
def runs(d,route,m):
 test=(d['mode']==m).to_numpy()
 train=(d['mode']==(m if route=='within' else ('Q' if m=='K' else 'K'))).to_numpy()
 group=d.bench.to_numpy() if route=='both' else d.uid.map(fold).to_numpy()
 for f in np.unique(group[test]):
    tr=np.where((group!=f)&train)[0];te=np.where((group==f)&test)[0]
    assert len(tr)>25 and not set(d.uid.iloc[tr])&set(d.uid.iloc[te])
    yield tr,te,str(f)
def paired(scores):
 y=scores.delta.to_numpy()
 p=scores.combined.to_numpy();q=scores.local.to_numpy()
 return np.array([auc(y,p),auc(y,p)-auc(y,q),100*np.mean((p>0)*y),100*np.mean(((p>0)*1.-(q>0))*y),100*np.mean(-1.*(p<=0)*y),np.mean((p-y)**2-(q-y)**2)])
def predict(x,y,folds,w):
 out=np.zeros(len(y))
 for tr,te,f in folds:
    coef=fit(x[tr],y[tr],w[tr])
    out[te]=coef[0]+x[te]@coef[1:]
 return out
