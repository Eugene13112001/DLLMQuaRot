from blocks import *
from scipy.stats import rankdata
def auc(y,p):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def ap(y,p):
 j=np.argsort(-p,kind='stable');z=y[j];end=np.flatnonzero(np.r_[np.diff(p[j])!=0,True]);cs=np.cumsum(z)[end]
 return (np.diff(np.r_[0,cs])*cs/(end+1)).sum()/max(1,sum(y))
def design(a):
 seq=a['seq'];n=len(a);st=a['steps']
 X=np.column_stack([st,a['revealed']/st,a['gate'],a['conf']/st,a['gap']/st,a['low']/st])
 def lag(z):
  out=np.roll(z,1,axis=0);out[seq==0]=0;return out
 avg=np.zeros_like(X)
 for i in range(1,n):
  if seq[i]:avg[i]=.75*avg[i-1]+.25*X[i-1]
 depth=np.log1p(a['block'].clip(0))[:,None]
 pre=np.c_[depth,lag(X),avg]
 at=np.c_[pre,*[a[k] for k in ['at_step','at_left','at_conf','at_gap','at_mean','at_sd','at_sep','at_near']]]
 h=np.column_stack([a['h'+str(k)] for k in range(56)])
 return dict(depth=depth,pre=pre,prevH=np.c_[pre,lag(h)],at=at,token=np.c_[at,a['at_token'],a['at_entropy']],hidden=np.c_[at,a['at_token'],a['at_entropy'],h])
def fit(x,y,u):
 mu=x.mean(0);sd=x.std(0).clip(1e-6);b=np.c_[np.ones(len(x)),((x-mu)/sd).clip(-5,5)]
 _,j,c=np.unique(u,return_counts=True,return_inverse=True)
 w=1/c[j];w/=w.mean()
 def obj(v):
  z=b@v
  return ((np.logaddexp(0,z)-y*z)@w+15*v[1:]@v[1:],b.T@((expit(z)-y)*w)+np.r_[0,30*v[1:]])
 res=minimize(obj,np.zeros(b.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':300})
 assert res.success,res.message
 return mu,sd,res.x
def predict(model,x):
 mu,sd,v=model
 return expit(v[0]+((x-mu)/sd).clip(-5,5)@v[1:])
def main(kind):
 O=Path(kind);a=read(kind);X=design(a);m=a['mode'];uid=a['uid'];eligible=a['block']>=32;gate=a['gate']>0
 assert not np.any((a['gate']>0)&~eligible)
 ids=sorted(set(uid));rng=np.random.default_rng(74002)
 folds={}
 for ds in sorted(set(a['ds'])):
  group=sorted(set(uid[a['ds']==ds]));rng.shuffle(group)
  for i,key in enumerate(group):folds[key]=i%5
 (O/'folds.json').write_text(json.dumps(folds,indent=1));fold=np.array([folds[k] for k in uid])
 np.savez_compressed(O/'features.npz',**X)
 prev=['depth','pre']+(['prevH'] if kind=='H64' else [])
 now=['at']+(['token','hidden'] if kind=='H64' else [])
 goals=[('pre_any',eligible,a['flip']>0,prev),('pre_critical',eligible,a['flip']>=2,prev),('pre_checks',eligible,a['gate']>=2,prev),('at_critical',gate,a['flip']>=2,now),('at_any',gate,a['flip']>0,now),('future',gate,a['flip']>a['first_flip'],now),('more_checks',gate,a['gate']>=2,now),('future_given_check',a['gate']>=2,a['flip']>a['first_flip'],now)]
 if kind=='H35':
  goals+=[('pre_benefit',eligible,a['fixed']>a['lost'],['pre']),('at_benefit',gate,a['fixed']>a['lost'],['at']),('at_harm',gate,a['lost']>a['fixed'],['at'])]
 for l in ['pure','mixed']:
  goals.extend([('pre_'+l,eligible,a[l]>0,['pre']),('at_'+l,gate,a[l]>0,now)])
 predictions={};models={};metrics=[];tasks=[];tests=[]
 for goal,mask,y,features in goals:
  for name in features:
   for s in ['Q','K','both']:
    p=np.full(len(a),np.nan);sel=np.zeros(len(a),bool)
    key='_'.join([goal,name,s])
    for k in range(5):
     tr=mask&(fold!=k)&((s=='both')|(m==s));te=mask&(fold==k)
     assert not set(uid[tr])&set(uid[te]) and y[tr].any()
     model=fit(X[name][tr],y[tr],uid[tr])
     th=np.quantile(predict(model,X[name][tr]),.90)
     models[key+'_'+str(k)]=np.r_[*model,th]
     p[te]=predict(model,X[name][te]);sel[te]=p[te]>th
    assert np.isfinite(p[mask]).all()
    predictions[key]=p;predictions[key+'_selected']=sel
    mass=a['flip']-a['first_flip'] if goal.startswith('future') else a['flip']
    for t in 'QK':
     j=np.where(mask&(m==t))[0];z=y[j];v=p[j];w=sel[j];r=mass[j]
     top=np.argsort(-v,kind='stable')[:int(np.ceil(len(v)*.1))]
     head=dict(goal=goal,feature=name,source=s,target=t)
     aa=[]
     for task in sorted(set(uid[j])):
      ix=uid[j]==task;sc=auc(z[ix],v[ix]);aa.append(sc)
      tasks.append(dict(**head,uid=task,n=ix.sum(),pos=sum(z[ix]),auc=sc,chosen=w[ix].sum(),hit=sum(z[ix]&w[ix])))
     aa=np.array(aa);aa=aa[np.isfinite(aa)]
     lo,hi=np.percentile(rng.choice(aa,(2000,len(aa))).mean(1),[2.5,97.5]) if len(aa) else (np.nan,np.nan)
     metrics.append(dict(**head,n=len(j),pos=z.sum(),base=z.mean(),auc=auc(z,v),ap=ap(z,v),macro_n=len(aa),macro=aa.mean() if len(aa) else np.nan,lo=lo,hi=hi,chosen=w.sum(),coverage=w.mean(),precision=sum(w&z)/max(1,w.sum()),recall=sum(w&z)/max(1,z.sum()),flip_capture=r[w].sum()/max(1,r.sum()),top10_recall=z[top].sum()/max(1,z.sum()),top10_flip_capture=r[top].sum()/max(1,r.sum()),fixed=a['fixed'][j][w].sum(),lost=a['lost'][j][w].sum()))
  print(kind,goal,len(metrics),flush=True)
 save(O/'metrics.csv',metrics);save(O/'task_metrics.csv',tasks)
 np.savez_compressed(O/'models.npz',**models);np.savez_compressed(O/'predictions.npz',**predictions)
if __name__=='__main__':main(sys.argv[1])
