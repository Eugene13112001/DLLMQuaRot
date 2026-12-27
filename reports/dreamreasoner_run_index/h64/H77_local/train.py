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
if __name__=='__main__':
 R=read('main');assert len(R)==40878
 u=col('uid',str);m=col('mode',str);k=col('kind',str);ds=col('ds',str)
 foldmap=json.loads(Path("folds.json").read_text()) if Path("folds.json").exists() else {g:json.loads(Path('../H74_local',g,'folds.json').read_text()) for g in set(k)}
 folds=np.array([foldmap[g][v] for g,v in zip(k,u)])
 Path('folds.json').write_text(json.dumps(foldmap,indent=1))
 v=col('valid')==1;flip=col('flip')==1;eff=col('effect');pure=col('pure');st=col('swap_pure')
 base='step left top gap third sep near mean a c'.split()
 hist=['hist']+[a for a in R[0] if a.startswith('lag')]
 names={'current':['logdepth']+base,'history':['logdepth']+base+hist}
 Z={key:np.column_stack([np.log1p(col('block')) if n=='logdepth' else col(n) for n in nn]) for key,nn in names.items()}
 Path('names.json').write_text(json.dumps(names))
 elig=v&(col('remaining')>=4)
 tasks={'impact':(elig,col('rate')>=.5),'rank':(elig&(col('pairs')>0),col('rank')>=.25),'flip':(v,flip),'benefit':((k=='H35')&(eff!=0),eff>0)}
 W={};scores={};met=[];splits=[];per=[];A={}
 for goal,(ix,y) in tasks.items():
  A[goal]=ix;A[goal+'_y']=y
  for feature,x in Z.items():
   for route in ['cv','external'] if goal!='benefit' else ['cv']:
    for source in ['both','Q','K']:
     key='_'.join((goal,feature,route,source));p=np.full(len(y),np.nan)
     for g in range(5) if route=='cv' else ['H35','H64']:
      hold=folds==g if route=='cv' else k==g
      tr=ix&~hold&((source=='both')|(m==source));te=ix&hold
      assert not set(u[tr])&set(u[te])
      w=fit(x[tr],y[tr],u[tr]);W[key+'_'+str(g)]=w;p[te]=predict(w,x[te])
      splits.append(dict(key=key,hold=g,train=tr.sum(),test=te.sum(),pos=y[tr].sum()))
     assert np.array_equal(np.isfinite(p),ix);scores[key]=p
     for g in ['H35','H64']:
      for t in 'QK':
       groups={'all':ix}
       if goal in ['impact','rank']:groups.update(Pure=pure==1,Mixed=pure==0,Same=~flip)
       if goal=='benefit':groups.update(Pure=st==1,Mixed=st==0)
       if goal=='flip':groups.update(Pure=(pure==1)|~flip,Mixed=(pure==0)|~flip)
       for label,mask in groups.items():
        j=ix&(k==g)&(m==t)&mask
        if not j.any():continue
        head=dict(goal=goal,feature=feature,route=route,source=source,test=g,target=t,group=label)
        a=[]
        for task in np.unique(u[j]):
         z=j&(u==task);sc=auc(y[z],p[z])
         per.append(dict(**head,uid=task,n=z.sum(),pos=y[z].sum(),auc=sc))
         if np.isfinite(sc):a.append(sc)
        lo,hi=ci(a)
        met.append(dict(**head,n=j.sum(),pos=y[j].sum(),auc=auc(y[j],p[j]),brier=np.mean((p[j]-y[j])**2),tasks=len(a),macro=np.mean(a) if a else np.nan,lo=lo,hi=hi))
  print(goal,len(W),flush=True)
 save('metrics',met);save('task_metrics',per);save('splits',splits)
 for name,d in [('models',W),('predictions',scores),('inputs',dict(**A,**Z,k=k,m=m,u=u,ds=ds,folds=folds))]:np.savez_compressed(name+'.npz',**d)
