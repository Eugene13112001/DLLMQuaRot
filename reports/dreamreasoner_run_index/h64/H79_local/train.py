from common import *
import common
R=common.R=read('pairs');u=col('uid',str);m=col('mode',str);ds=col('ds',str);ty=col('type78',str);ab=col('pairtype',str)
effect=col('effect');answer=col('h17')-col('control');X=np.load('X.npy')
names=json.load(open('names.json'))['history'];x=dict(zip(names,X.T))
def orient(a):
 # risk of waiting for candidate a
 b='c' if a=='a' else 'a'
 z=[x[k] for k in ['logdepth','step','left','third','near','mean']]+[x['top']-(a=='c')*x['gap'],x['gap']*(1 if a=='a' else -1),x[a],x[b],x[a]-x[b]]
 for i in range(1,5):
  h='lag'+str(i)+'_'
  z+=[x[h+'rate'],x[h+'mae'],x[h+'gap']*(1 if a=='a' else -1)]
  for f in ['t','d','r']:z.extend([x[h+f+a],x[h+f+b]])
 return np.array(z).T
Z=np.stack([orient('a'),orient('c')],1)
def targets(f):return np.column_stack([col('B_'+f),col('A_'+f)]).astype(int)
def subsets():
 yield 'all',np.ones(len(R),bool)
 for a in ('Pure','Mixed','Same'):yield a,ty==a
 for a in ('Pure','Mixed'):yield 'AB'+a,ab==a
def modes():
 for a in ['all','Q','K']:yield a,(m==a)|(a=='all')
def unit(model,z,y,tr):
 return fit(z[tr].reshape(-1,z.shape[-1]),y[tr].ravel(),np.repeat(u[tr],2))
def score(w,z,te):return predict(w,z[te].reshape(-1,z.shape[-1])).reshape(-1,2)
def split(seed):
 rng=np.random.default_rng(seed);f=np.zeros(len(u),int)
 for d in np.unique(ds):
  for i,key in enumerate(rng.permutation(np.unique(u[ds==d]))):f[u==key]=i%5
 return f
def metrics(y,p,j):
 d=y[:,0]-y[:,1];v=p[:,0]-p[:,1];b=v>0
 k=j&(d!=0);t=j&(effect!=0);a=j&(answer!=0)
 return dict(n=j.sum(),active=k.sum(),auc_wait=auc(y[j].ravel().astype(bool),p[j].ravel()),brier=np.mean((y[j]-p[j])**2),direction=auc(d[k]>0,v[k]),right=(b[k]==(d[k]>0)).sum(),B=b[j].sum(),bf_n=t.sum(),bf_hit=((effect[t]>0)==b[t]).sum(),answers_n=a.sum(),answers_hit=((answer[a]>0)==b[a]).sum())
if __name__=='__main__':
 W={};P={};F={};result=[];cv=[];splits=[];full={}
 for target in ['changed','final_change']:
  y=targets(target)
  for feat,z in [('snapshot',Z[:,:,:11]),('history',Z)]:
   for src in ['all','Q','K']:
    base=(m==src)|(src=='all')
    for frac in ([.25,.5,.75,1.] if src=='all' and feat=='history' else [1.]):
     for seed in range(7901,7911):
      f=split(seed);rng=np.random.default_rng(seed+100);p=np.zeros((len(u),2))
      key=f'{target}_{feat}_{src}_{int(100*frac)}_{seed}'
      for h in range(5):
       te=f==h;pool=rng.permutation(np.unique(u[base&~te]));take=pool[:int(np.ceil(len(pool)*frac))]
       tr=base&np.isin(u,take);assert not set(u[tr])&set(u[te])
       w=unit(None,z,y,tr);p[te]=score(w,z,te)
       name=key+'_'+str(h);W[name]=w;F[name]=tr
       splits.append(dict(key=key,name=name,hold=h,ntrain=tr.sum(),train_uid=len(take),ntest=te.sum(),target=target,feat=feat,src=src,frac=frac,seed=seed))
      P[key]=p
      for t,j in modes():cv.append(dict(target=target,feature=feat,source=src,frac=frac,seed=seed,test=t,**metrics(y,p,j)))
     avg=np.mean([P[key.rsplit('_',1)[0]+'_'+str(i)] for i in range(7901,7911)],0)
     P[key.rsplit('_',1)[0]+'_mean']=avg
     for t,j in modes():
      for cat,part in subsets():
       if (part&j).any():result.append(dict(target=target,feature=feat,source=src,frac=frac,test=t,category=cat,**metrics(y,avg,part&j)))
    full[target+'_'+feat+'_'+src]=unit(None,z,y,base)
  print(target,len(W),flush=True)
 save('metrics',result);save('seeds',cv);save('splits',splits)
 for name,d in [('models',W),('refit',full),('training_masks',F),('predictions',P),('inputs',dict(Z=Z,changed=targets('changed'),final_change=targets('final_change'),uid=u,mode=m))]:np.savez_compressed(name+'.npz',**d)
