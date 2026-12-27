from predict import *
from scipy.stats import rankdata
def strat(uid,n,y,p):
 groups=defaultdict(list)
 for i,(k,v) in enumerate(zip(uid,n)):groups[k,int(v)].append(i)
 data=defaultdict(lambda:[0.,0])
 for (k,v),ix in groups.items():
  b=y[ix];pos=b.sum();pairs=pos*(len(ix)-pos)
  if pairs:
   data[k][0]+=pairs*auc(b,p[ix]);data[k][1]+=pairs
 scores=np.array([v[0]/v[1] for v in data.values()])
 lo,hi=np.percentile(np.random.default_rng(7404).choice(scores,(5000,len(scores))).mean(1),[2.5,97.5])
 return len(scores),scores.mean(),lo,hi
def load(k):
 a=np.genfromtxt(Path(k)/'blocks.csv',delimiter=',',names=True,usecols=range(22),dtype=None,encoding='utf8')
 return a,np.load(Path(k)/'features.npz')
D={k:load(k) for k in ['H35','H64']}
rows=[];transfer=[];models={};preds={};checks=[]
for k,(a,x) in D.items():
 print(k,len(a),flush=True)
 f=json.loads(Path(k,'folds.json').read_text());fold=np.array([f[i] for i in a['uid']])
 with np.load(Path(k,'models.npz')) as w,np.load(Path(k,'predictions.npz')) as p:
  for key in p.files:
   if key.endswith('_selected'):continue
   goal,name,s=key.rsplit('_',2);v=p[key];sel=p[key+'_selected'];mat=x[name];d=mat.shape[1]
   err=0
   for i in range(5):
    par=w[key+'_'+str(i)];ix=np.isfinite(v)&(fold==i)
    value=predict((par[:d],par[d:2*d],par[2*d:-1]),mat[ix])
    err=max(err,np.max(abs(value-v[ix])))
    assert np.array_equal(value>par[-1],sel[ix])
   assert err<1e-8
   checks.append(dict(dataset=k,key=key,models=5,error=err))
   if s!='both' or goal not in ['pre_critical','at_critical','future','at_benefit','pre_benefit']:continue
   y=a['flip']>=2 if goal.endswith('critical') else a['flip']>a['first_flip'] if goal=='future' else a['fixed']>a['lost']
   for t in 'QK':
    ix=(a['mode']==t)&np.isfinite(v)
    n,m,l,h=strat(a['uid'][ix],a['gate'][ix],y[ix],v[ix])
    rows.append(dict(dataset=k,goal=goal,feature=name,target=t,tasks=n,matched=m,lo=l,hi=h))
 for goal,name in [('pre_critical','pre'),('at_critical','at'),('future','at')]:
  other='H64' if k=='H35' else 'H35';b,xx=D[other]
  for s in ['Q','K','both']:
   tr=(a['block']>=32 if name=='pre' else a['gate']>0)&((s=='both')|(a['mode']==s))
   label=lambda z:z['flip']>=2 if goal.endswith('critical') else z['flip']>z['first_flip']
   model=fit(x[name][tr],label(a)[tr],a['uid'][tr])
   th=np.quantile(predict(model,x[name][tr]),.90)
   key=k+'_'+goal+'_'+s;models[key]=np.r_[*model,th]
   preds[key]=predict(model,xx[name])
   for t in 'QK':
    te=(b['block']>=32 if name=='pre' else b['gate']>0)&(b['mode']==t)
    y=label(b)[te];v=preds[key][te];w=v>th
    transfer.append(dict(train=k,test=other,goal=goal,source=s,target=t,auc=auc(y,v),base=y.mean(),coverage=w.mean(),precision=y[w].mean(),recall=sum(y&w)/sum(y)))
save('matched.csv',rows);save('transfer.csv',transfer);save('verification.csv',checks)
np.savez_compressed('transfer_models.npz',**models);np.savez_compressed('transfer_scores.npz',**preds)
print('Verified',len(checks)*5,'models')
