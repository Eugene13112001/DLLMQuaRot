from common import *
import common
R=common.R=read('events');u=col('uid',str);m=col('mode',str);ds=col('ds',str)
tasks=np.unique(u);assert len(tasks)==26
features='step left top gap third sep near mean a c hist entropyA entropyB marginA marginB'.split()+[k for k in R[0] if k.startswith('lag')]
hs=[k for k in R[0] if k.startswith(('h8_','h17_','h26_','h35_'))]
X={k:col(k) for k in features+hs};X['depth']=np.log1p(col('block').clip(0));features.append('depth')
blocks={'base':features,'hidden':hs,'full':features+hs}
for l in (8,17,26,35):blocks[str(l)]=features+[k for k in hs if k.startswith('h%d_'%l)]
yall={'next':col('changed'),'final':col('final_change'),'flip':col('flip'),'spread':(col('rate')>=.5).astype(float)}
assert np.array_equal(col('sep'),abs(col('a')-col('c')))
W={};P={};F={};stats=[];per=[];coef=[];metadata=[]
fold=np.zeros(len(u),int);rng=np.random.default_rng(8001)
for i,t in enumerate(rng.permutation(tasks)):fold[u==t]=i%5
np.save('fold.npy',fold);json.dump(blocks,open('features.json','w'))
def arr(xs):return np.stack([X[k] for k in xs],1)
for target,y in yall.items():
 for model,featureset in blocks.items():
  x=arr(featureset);assert np.isfinite(x).all()
  for src in (['all','Q','K'] if model in ['base','full'] else ['all']):
   name=target+'_'+model+'_'+src;p=np.zeros(len(y))
   for i in range(5):
    train=(fold!=i)&((src=='all')|(m==src));test=fold==i
    assert not set(u[train])&set(u[test])
    k=name+'_'+str(i);F[k]=train;w=W[k]=fit(x[train],y[train],u[train]);p[test]=predict(w,x[test])
    if model=='full' and src=='all':
     for f,v in zip(featureset,w[-len(featureset):]):coef.append(dict(target=target,fold=i,feature=f,weight=v))
   P[name]=p
 print(target,flush=True)
np.savez_compressed('weights.npz',**W);np.savez_compressed('predictions.npz',**P);np.savez_compressed('masks.npz',**F);save('coefficients',coef)
W=np.load('weights.npz');P=dict(np.load('predictions.npz'))
for k in W.files:
 target,model,src,i=k.split('_');j=fold==int(i)
 assert np.allclose(predict(W[k],arr(blocks[model])[j]),P[k.rsplit('_',1)[0]][j],atol=1e-10,rtol=0)
print('Verified',len(W.files))
for target,y in yall.items():
 for test in ['Q','K','all']:
  for src in ['all','K','Q']:
   if test=='all' and src!='all':continue
   for typ,jj in [('all',m!=''),('Pure',col('pure')==1),('Mixed',col('pure')==0),('Same',col('pure')<0),('early',col('block')<4096),('late',col('block')>=4096)]:
    if typ!='all' and target=='flip':continue
    ix=jj&((m==test)|(test=='all'))
    for model in blocks:
     name=target+'_'+model+'_'+src
     if name not in P or (typ!='all' and model not in ['base','full']):continue
     p=P[name];b=P[target+'_base_'+src];a=[];base=[]
     for t in tasks:
      j=ix&(u==t)
      if len(np.unique(y[j]))<2:continue
      a.append(auc(y[j]>0,p[j]));base.append(auc(y[j]>0,b[j]))
      per.append(dict(name=name,test=test,cat=typ,task=t,n=j.sum(),auc=a[-1],base=base[-1]))
     if not a:continue
     diff=np.array(a)-base;lo,hi=np.percentile(rng.choice(diff,(10000,len(a))).mean(1),[2.5,97.5])
     stats.append(dict(target=target,test=test,src=src,cat=typ,model=model,n=ix.sum(),rate=y[ix].mean(),tasks=len(a),auc=np.mean(a),gain=diff.mean(),lo=lo,hi=hi,wins=(diff>0).sum(),pooled=auc(y[ix]>0,p[ix])))
save('summary',stats);save('tasks',per)

