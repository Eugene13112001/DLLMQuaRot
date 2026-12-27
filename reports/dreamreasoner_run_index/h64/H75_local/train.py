import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,csv,json
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
from scipy.stats import rankdata
def save(f,x):
 with open(f,'w',newline='') as g:
  w=csv.DictWriter(g,x[0]);w.writeheader();w.writerows(x)
def fit(x,y,u):
 mu=x.mean(0);sd=x.std(0).clip(1e-6);b=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-5,5)]
 _,j,c=np.unique(u,return_counts=True,return_inverse=True)
 w=1/c[j];w/=w.mean();Y=np.eye(3)[np.sign(y).astype(int)+1]
 def obj(v):
  V=v.reshape(-1,3);z=b@V
  return -(log_softmax(z,axis=1)*Y).sum(1)@w+15*(V[1:]**2).sum(),(b.T@((softmax(z,axis=1)-Y)*w[:,None])+30*np.vstack([np.zeros((1,3)),V[1:]])).ravel()
 r=minimize(obj,np.zeros(3*b.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':250})
 assert r.success
 return np.r_[mu,sd,r.x]
def predict(m,x):
 d=x.shape[1];b=np.c_[np.ones(len(x)),((x-m[:d])/m[d:d*2]).clip(-5,5)]
 return softmax(b@m[2*d:].reshape(-1,3),axis=1)
def auc(y,v):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def assess(y,p,u,head):
 z=y>0;v=p[:,2]-p[:,0];ix=y!=0;w=v>0
 sc=[];delta=[]
 for k in np.unique(u):
  t=k==u;i=t&ix
  if z[i].any() and (~z[i]).any():sc.append(auc(z[i],v[i]))
  delta.append(-y[t&~w].sum())
 rng=np.random.default_rng(7511)
 def ci(a,fn):
  if not len(a):return np.nan,np.nan
  return np.percentile(fn(rng.choice(a,(2000,len(a))),1),[2.5,97.5])
 l,h=ci(sc,np.mean);dl,dh=ci(delta,np.sum)
 return dict(**head,n=len(y),tasks=len(delta),positive=sum(z),negative=sum(y<0),neutral=sum(~ix),auc_pos=auc(z,p[:,2]),auc_neg=auc(y<0,p[:,0]),direction=auc(z[ix],v[ix]),macro_tasks=len(sc),macro=np.mean(sc) if sc else np.nan,lo=l,hi=h,all_net=int(y.sum()),selected=sum(w),selected_net=int(y[w].sum()),delta=sum(delta),delta_lo=dl,delta_hi=dh,brier=np.mean(((p-np.eye(3)[np.sign(y).astype(int)+1])**2).sum(1)))
def read(f):return np.genfromtxt(f+'.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
B=read('blocks');E=read('events');I=np.load('inputs.npz')
assert len(E)==40878 and len(B)==66818
base=I['pre'];A=np.column_stack([E[k] for k in 'conf gap third left sep near mean sd a c'.split()])
L=np.column_stack([E[k] for k in 'margin localdiff localgap localdist swap'.split()])
features={};targets={};models={};preds={};metrics=[];splits=[]
for stage,k in [('pre',0),('first',1),('local',1),('second',2),('third',3),('future',1),('token',1),('hidden',1)]:
 ids=np.flatnonzero((B['block']>=32)&(B['gates']>=k));starts=B['start'][ids]
 x=base[ids]
 for offset in range(k):
  idx=starts+offset;assert np.array_equal(E['bid'][idx],ids)
  x=np.c_[x,A[idx]]
 if stage=='local':x=np.c_[x,L[starts]]
 if stage in ['token','hidden']:x=np.c_[x,I['hidden'][starts,:(5 if stage=='token' else 31)]]
 features[stage]=x;features[stage+'_ids']=ids
 b=B[ids];u=b['uid'];m=b['mode'];f=b['fold'];kind=b['kind'];ds=b['ds']
 for action in ['h17','runner']:
  if (stage=='local' and action!='h17') or (stage in ['token','hidden'] and action=='h17'):continue
  for cat in ['all','pure','mixed']:
   weights=E[action]*((cat=='all')|(E[action+'_pure']==int(cat=='pure')))*(E['idx']>int(stage=='future'))
   y=np.bincount(E['bid'],weights,minlength=len(B))[ids].astype(int)
   label='_'.join([stage,action,cat]);targets[label]=y
   for group in (['H35'] if action=='h17' else ['H64'] if stage in ['token','hidden'] else ['H35','H64']):
    pool=kind==group
    domain=np.where(ds=='code','code','math') if group=='H64' else ds
    for route in ['cv','domain']+(['external'] if action=='runner' and stage not in ['token','hidden'] else []):
     groups=sorted(set(domain[pool])) if route=='domain' else range(5) if route=='cv' else [0]
     for source in ['both','Q','K']:
      key='_'.join([label,group,route,source]);p=np.full((len(ids),3),np.nan)
      for g in groups:
       hold=(domain==g) if route=='domain' else (f==g) if route=='cv' else np.ones(len(ids),bool)
       te=pool&hold;tr=((pool&~hold) if route!='external' else ~pool)&((source=='both')|(m==source))
       if not te.any():continue
       assert not np.any(te&tr)
       if route!='external':assert not set(u[te])&set(u[tr])
       model=fit(x[tr],y[tr],u[tr]);p[te]=predict(model,x[te]);name=key+'_'+str(g)
       models[name]=model
       splits.append(dict(key=key,name=name,ntrain=tr.sum(),ntest=te.sum(),pos=sum(y[tr]>0),neg=sum(y[tr]<0),hold=g))
      assert np.isfinite(p[pool]).all()
      preds[key]=p
      for t in 'QK':
       for sub in (['all']+list(groups) if route=='domain' else ['all']):
        j=pool&(m==t)&((sub=='all')|(domain==sub))
        metrics.append(assess(y[j],p[j],u[j],dict(stage=stage,action=action,category=cat,test=group,route=route,source=source,target=t,subset=sub)))
 print(stage,len(metrics),len(models),flush=True)
save('metrics.csv',metrics);save('splits.csv',splits)
for name,a in [('features',features),('targets',targets),('models',models),('predictions',preds)]:np.savez_compressed(name+'.npz',**a)
print('complete')
