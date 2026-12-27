from common import *
import common
I=np.load('inputs.npz');W=np.load('models.npz');P=np.load('scores.npz')
V=[]
for r in read('splits'):
 key=r['key'];goal,name,src,route=key.split('_');h=r['hold']
 ix=np.isfinite(P[key])&((I['fold']==int(h)) if route=='cv' else (I['kind']==h))
 assert ix.sum()==int(r['test'])
 err=np.max(abs(predict(W[key+'_'+h],I[name][ix])-P[key][ix]))
 assert err<1e-8
 V.append(dict(**r,error=err))
assert len(V)==160;save('verified',V)
R=common.R=read('events');k=col('kind',str);m=col('mode',str);u=col('uid',str)
fm=json.load(open('folds.json'))['H35'];f=np.array([fm.get(i,0) for i in u])
x=np.column_stack([np.log1p(col('block')) if n=='logdepth' else col(n) for n in json.load(open('names.json'))['history']])
third=col('action',str)=='third';pure=col('pure');flip=col('flip');D=col('block')
assert len(R)==104069 and sum(third[:40878])==892 and np.array_equal(x[:40878],I['history'])
out=[];pred={};policy=[]
for goal in ['changed','final','next','rise','priority']:
 y={'changed':col('changed')==1,'final':col('final_change')==1,'next':col('next_pick')==1,'rise':col('delta')>0,'priority':col('runner')==1}[goal]
 ix=np.isin(col('runner'),[-1,1]) if goal=='priority' else ~third
 assert np.array_equal(ix[:40878],np.isfinite(P[goal+'_history_both_cv']))
 for src in ['both','Q','K']:
  p=np.full(len(R),np.nan);key=goal+'_history_'+src+'_cv'
  for i in range(5):
   j=f==i;p[j]=predict(W[key+'_'+str(i)],x[j])
  j=np.isin(k,['H35','H64'])
  for i in range(5):
   a=np.flatnonzero(I['fold']==i);p[a]=predict(W[key+'_'+str(i)],x[a])
  assert np.allclose(p[j][ix[j]],P[key][ix[j]])
  pred[key]=p
  if goal=='priority':
   for ds in ['H35','H64','Rank']:
    for t in 'QK':
     a=(m==t)&(k==ds);b=a&(p>.5);r=col('runner')
     policy.append(dict(kind=ds,target=t,train=src,n=a.sum(),swaps=b.sum(),fixed=sum0 if False else (r[b]==1).sum(),spoiled=(r[b]==-1).sum(),net=r[b].sum(),pure_fixed=((pure[b]==1)&(r[b]==1)).sum(),mixed_fixed=((pure[b]==0)&(r[b]==1)).sum()))
  for ds in sorted(set(k)):
   for t in sorted(set(m[k==ds])):
    base=ix&(k==ds)&(m==t)
    for cat,v in [('all',base),('Pure',(pure==1)|((goal=='priority')&(flip==0))),('Mixed',(pure==0)|((goal=='priority')&(flip==0))),('0-4K',D<4096),('4-8K',(D>=4096)&(D<8192)),('8-16K',(D>=8192)&(D<16384)),('16K+',D>=16384)]:
     a=base&v
     if a.any():out.append(dict(kind=ds,mode=t,train=src,goal=goal,group=cat,n=a.sum(),pos=y[a].sum(),auc=auc(y[a],p[a])))
save('transfer',out);save('priority_policy',policy);np.savez_compressed('transfer_scores.npz',**pred)
print('OK')
