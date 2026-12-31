from pathlib import Path
import numpy as np,pandas as pd,hashlib,json
from scipy.special import expit,logit
from scipy.stats import rankdata,binomtest,ttest_1samp
R=Path('out')
O=R/'h179_offline'
O.mkdir(exist_ok=True)
modes=['Q','K']
sources=['H35','H115','H82','H104','H64','H84']
def save(t,name):
    f=O/(name+'.csv.gz' if name.endswith('_gz') else name+'.csv')
    pd.DataFrame(t).to_csv(f,index=False,compression={'method':'gzip','compresslevel':2,'mtime':0} if f.suffix=='.gz' else None)
def read(n):return pd.read_csv(O/(n+'.csv.gz' if n.endswith('_gz') else n+'.csv'),float_precision='round_trip',low_memory=False)
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
files={}
def source(folder,name,**kw):
    d=R/folder; f=d/name
    h=sha(f)
    assert h+'  '+name in (d/'SHA256.txt').read_text('utf8').splitlines(),name
    files[str(f)]=h
    return pd.read_csv(f,float_precision='round_trip',**kw)
def record(name,x):
    (O/(name+'.json')).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8')
def holm(t,col='p'):
    p=t[col].dropna().sort_values()
    t.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(p),0,-1)))
    return t
def paired(a,rng):
    a=np.asarray(a);n=len(a);nz=a[np.abs(a)>1e-12];k=len(nz)
    if n<2:return dict(tasks=n)
    lo,hi=np.quantile(rng.choice(a,(10000,n)).mean(1),[.025,.975])
    loo=(a.sum()-a)/(n-1)
    if k<=16:
        z=np.zeros(1)
        for v in nz:z=np.r_[z+v,z-v]
        p=np.mean(abs(z)>=abs(a.sum())-1e-10)
    else:
        ties=0
        for _ in range(50):
            s=(rng.integers(2,size=(1000,k),dtype=np.int8)*2-1)@nz
            ties+=np.sum(abs(s)>=abs(a.sum())-1e-10)
        p=(1+ties)/50001
    return dict(tasks=n,diff=a.mean(),lo=lo,hi=hi,positive=sum(nz>0),negative=sum(nz<0),
        loo_min=loo.min(),loo_max=loo.max(),p=p,sign=binomtest(sum(nz>0),k).pvalue if k else 1.)
def auc(y,x):
    y=np.asarray(y,dtype=bool);n=y.sum()
    return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)) if 0<n<len(y) else np.nan
