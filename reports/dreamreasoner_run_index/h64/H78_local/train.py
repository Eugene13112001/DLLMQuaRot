from common import *
import common,itertools
R=common.R=list(itertools.islice(csv.DictReader(open('events.csv')),40878))
k=col('kind',str);m=col('mode',str);u=col('uid',str);act=col('action',str);pure=col('pure');flip=col('flip')
assert sum(k=='H35')==31138 and sum(k=='H64')==9740
fm=json.load(open('folds.json'));fold=np.array([fm[g][v] for g,v in zip(k,u)])
X={s:np.column_stack([np.log1p(col('block')) if n=='logdepth' else col(n) for n in names]) for s,names in json.load(open('names.json')).items()}
masks={'changed':act!='third','final':col('delay')>0,'next':act!='third','rise':act!='third','priority':(col('runner')!=0)}
Y={'changed':col('changed')==1,'final':col('final_change')==1,'next':col('next_pick')==1,'rise':col('delta')>0,'priority':col('runner')==1}
W={};P={};stats=[];audit=[];by=[]
for goal,y in Y.items():
 ix=masks[goal]
 for feat,x in X.items():
  for src in ['both','Q','K']:
   for route in ['cv','external'] if src=='both' and feat=='history' else ['cv']:
    key='_'.join([goal,feat,src,route]);v=np.full(len(y),np.nan)
    for h in range(5) if route=='cv' else ['H35','H64']:
     hold=(fold==h) if route=='cv' else (k==h)
     tr=ix&~hold&((m==src)|(src=='both'));te=ix&hold
     assert not set(u[tr])&set(u[te])
     w=fit(x[tr],y[tr],u[tr]);W[key+'_'+str(h)]=w;v[te]=predict(w,x[te])
     audit.append(dict(key=key,hold=h,train=tr.sum(),test=te.sum(),pos=y[tr].sum()))
    assert np.array_equal(np.isfinite(v),ix)
    P[key]=v
    for ds in ['H35','H64']:
     for t in 'QK':
      base=(k==ds)&(m==t)&ix
      groups={'all':base,'A':act=='A','B':act=='B','Same':flip==0,'Pure':pure==1,'Mixed':pure==0}
      if goal=='priority':groups={'all':base,'Pure':(pure==1)|(flip==0),'Mixed':(pure==0)|(flip==0)}
      for label,b in groups.items():
       j=base&b
       if not j.any():continue
       head=dict(goal=goal,feature=feat,train=src,route=route,dataset=ds,target=t,group=label)
       a=[]
       if label=='all':
        for task in np.unique(u[j]):
         z=j&(u==task);sc=auc(y[z],v[z])
         by.append(dict(**head,uid=task,n=z.sum(),pos=y[z].sum(),auc=sc))
         if np.isfinite(sc):a.append(sc)
       lo,hi=ci(a)
       stats.append(dict(**head,n=j.sum(),pos=y[j].sum(),auc=auc(y[j],v[j]),brier=np.mean((v[j]-y[j])**2),tasks=len(a),macro=np.mean(a) if a else np.nan,lo=lo,hi=hi))
 print(goal,len(W),flush=True)
save('metrics',stats);save('task_metrics',by);save('splits',audit)
np.savez_compressed('models.npz',**W);np.savez_compressed('scores.npz',**P)
np.savez_compressed('inputs.npz',**X,fold=fold,kind=k,mode=m,uid=u,**Y)
