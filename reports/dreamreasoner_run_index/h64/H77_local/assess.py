from train import *
import train
R=train.R=read('main');T=read('main_traces');idx=np.repeat(np.arange(len(T)),[int(t['gate']) for t in T])
I=np.load('inputs.npz');W=np.load('models.npz');P=np.load('predictions.npz')
checks=[];k=I['k'];m=I['m'];u=I['u'];fold=I['folds']
for r in read('splits'):
 key=r['key'];g,x,route,s=key.split('_');h=r['hold'];te=I[g]&(fold==int(h) if route=='cv' else k==h)
 assert te.sum()==int(r['test'])
 err=np.max(abs(P[key][te]-predict(W[key+'_'+h],I[x][te])))
 assert err<1e-8
 checks.append(dict(**r,error=err))
assert len(checks)==156;save('verified',checks)
score=P['impact_history_cv_both'];eligible=I['impact'];pure=col('pure');sp=col('swap_pure');flip=col('flip');effect=col('effect');strong=I['impact_y']
def count(i):return np.bincount(idx,weights=i,minlength=len(T))
def paired(j,a,b,y):
 def av(i):
  n=count(i);return count(i*y)/n.clip(1),n
 l,n=av(j&a);h,v=av(j&b);d=(v*n)>0
 diff=h[d]-l[d];lo,hi=ci(diff)
 return dict(tasks=d.sum(),low=l[d].mean(),high=h[d].mean(),delta=diff.mean(),lo=lo,hi=hi)
res=[];sel=[];contr=[];study=[];blockrows=[]
for ds in ['H35','H64']:
 for t in 'QK':
  j=eligible&(k==ds)&(m==t)
  for what,y in [('high',strong),('rate',col('rate')),('rank',col('rank')),('conf',col('mae'))]:
   contr.append(dict(dataset=ds,mode=t,target=what,**paired(j&(y>=0),pure==1,pure==0,y)))
  for name,hi in [('observed',strong),('predicted',score>=.5)]:
   for label,flag in [('all',flip==1),('Pure',pure==1),('Mixed',pure==0)]:
    res.append(dict(kind=ds,mode=t,score=name,cat=label,measure='flip',**paired(j,~hi,hi,flag)))
    if ds=='H35':
     z=effect*((label=='all')|(sp==int(label=='Pure')))
     res.append(dict(kind=ds,mode=t,score=name,cat=label,measure='net',**paired(j,~hi,hi,z)))
     for v,mask in [('high',hi),('low',~hi)]:
      q=j&mask;sel.append(dict(mode=t,score=name,cat=label,group=v,n=q.sum(),fixed=(z[q]>0).sum(),spoiled=(z[q]<0).sum(),net=z[q].sum(),per100=100*z[q].mean()))
  if ds=='H35':
   for tt in np.unique(idx[j]):
    a=j&(idx==tt);r=T[tt]
    block=col_block[a] if False else np.array([int(R[i]['block']) for i in np.flatnonzero(a)])
    bids,first=np.unique(block,return_index=True)
    blockrows.append(dict(mode=t,key=r['key'],control=r['control'],h17=r['h17'],blocks=len(first),pred_high=np.mean(score[a][first]>=.5),mean_score=score[a][first].mean(),observed_high=strong[a][first].mean()))
from scipy.stats import mannwhitneyu
for t in 'QK':
 for c in ['0','1']:
  for feat in ['pred_high','mean_score','observed_high']:
   a,b=[np.array([r[feat] for r in blockrows if r['mode']==t and r['control']==c and (r['h17']!=c)==v]) for v in [True,False]]
   study.append(dict(mode=t,control=c,feature=feat,n=len(a),base_n=len(b),changed=a.mean(),baseline=b.mean(),p=mannwhitneyu(a,b,method='asymptotic').pvalue))
v=0
for i,r in enumerate(sorted(study,key=lambda x:x['p'])):
 v=max(v,min(1,r['p']*(len(study)-i)));r['holm']=v
for n,r in [('mixed_vs_pure',contr),('EF',res),('selection',sel),('block_outcomes',blockrows),('G_block',study)]:save(n,r)
print('OK',len(checks),min(r['holm'] for r in study))
