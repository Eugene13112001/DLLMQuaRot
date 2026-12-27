import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,sys,json,csv,hashlib,gzip
from pathlib import Path
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from collections import defaultdict
def save(p,rows):
 with open(p,'w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def read(kind):
 a=np.genfromtxt(Path(kind)/'blocks.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
 return a
def share(x,k):
 if not x.sum():return np.nan
 return np.partition(x,-k)[-k:].sum()/x.sum()
def conc(kind,a):
 out=[];test=[];per=[];rng=np.random.default_rng(7401)
 for mode in 'QK':
  for ds in ['all',*sorted(set(a['ds']))]:
   b=a[(a['mode']==mode)&(a['block']>=32)&((ds=='all')|(a['ds']==ds))]
   for scope in ['eligible','gated']:
    v=b if scope=='eligible' else b[b['gate']>0]
    for target in ['flip','pure','mixed']+(['fixed','lost'] if kind=='H35' else []):
     x=v[target]
     out.append(dict(mode=mode,ds=ds,scope=scope,target=target,blocks=len(x),gates=sum(v['gate']),events=sum(x),oneplus=sum(x>0),two_plus=sum(x>=2),three_plus=sum(x>=3),mass_two_plus=x[x>=2].sum()/max(1,x.sum()),**{'top'+str(p):share(x,int(np.ceil(len(x)*p/100))) for p in (1,5,10,20)}))
  b=a[(a['mode']==mode)&(a['gate']>0)]
  ids=[np.flatnonzero(b['uid']==uid) for uid in sorted(set(b['uid']))]
  slots=[np.repeat(j,b['gate'][j]) for j in ids]
  for j in ids:
   x=b['flip'][j];per.append(dict(mode=mode,uid=b['uid'][j[0]],gated=len(j),gate=sum(b['gate'][j]),flip=sum(x),top10=share(x,int(np.ceil(.1*len(j))))))
  for label in ['flip','pure','mixed']:
   x=b[label];k=int(np.ceil(.1*len(b)));sizes=[sum(x[j]) for j in ids]
   def metrics(x):return [share(x,k),np.sum(x*(x-1)//2),np.sum(x>=2)]
   obs=metrics(x);null=[]
   for _ in range(1000):
    idx=np.concatenate([rng.choice(slot,size=n,replace=False) for slot,n in zip(slots,sizes) if n])
    null.append(metrics(np.bincount(idx,minlength=len(x))))
   for l,ob,vals in zip(['top10','pairs','blocks_ge2'],obs,np.array(null).T):
    test.append(dict(mode=mode,target=label,metric=l,observed=ob,expected=vals.mean(),lo=np.quantile(vals,.025),hi=np.quantile(vals,.975),p_high=(1+sum(vals>=ob))/1001,p_low=(1+sum(vals<=ob))/1001))
 save(Path(kind)/'concentration.csv',out);save(Path(kind)/'null.csv',test);save(Path(kind)/'per_trace.csv',per)
 for r in out:
  if r['ds']=='all' and r['target']=='flip':print(r)
if __name__=='__main__':conc(sys.argv[1],read(sys.argv[1]))
