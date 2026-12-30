from analysis import *
from fit import design,solve
s=get('pairs.csv.gz').merge(get('spill.csv.gz')[['id','rest','frac_diff','influence']],on='id',validate='1:1')
b,g=design(s,'L');c,h=design(s,'R')
bank={'basic':pd.concat([b,c],axis=1).to_numpy(),'geometry':pd.concat([g,h],axis=1).to_numpy(),'combined':pd.concat([b,c,g,h],axis=1).to_numpy()}
def kernel(x):
 return .5*(x[::2,::2]+x[1::2,1::2])
gram=np.load('grams.npz')
for k in gram:bank['layer'+k]=kernel(gram[k].astype(float))
bank['all4']=sum(bank['layer'+k] for k in gram)/4
pred={};state={};fits=[]
for name,x in bank.items():
 score=np.full(len(s),np.nan)
 for q in 'QK':
  for j in range(5):
   i=np.flatnonzero((s['14201']!=j)&(s['mode']!=q)&(s.rest>0))
   z=np.flatnonzero((s['14201']==j)&(s['mode']==q))
   assert not set(s.uid[i])&set(s.uid[z])
   ids=s.uid[i];w=1/ids.map(ids.value_counts()).values;w=w/w.mean()
   y=s.frac_diff.to_numpy()[i]
   key=f'{name}_{q}_{j}'
   if x.shape[1]==len(s):
    alpha=solve(x[np.ix_(i,i)]+1+np.diag(1/w),y,assume_a='pos')
    score[z]=(x[np.ix_(z,i)]+1)@alpha
    state[key+'_dual']=alpha;state[key+'_row']=i
   else:
    m=x[i].mean(0);sd=x[i].std(0);sd[sd<1e-8]=1
    r=np.c_[np.clip((x-m)/sd,-5,5),np.ones(len(x))]
    a=r[i].T*w
    coef=solve(a@r[i]+np.diag([100.]*(r.shape[1]-1)+[0]),a@y,assume_a='pos')
    score[z]=r[z]@coef
    state[key+'_coef']=coef;state[key+'_mean']=m;state[key+'_sd']=sd
   fits.append(dict(key=key,n=len(i),tasks=len(set(ids)),test=len(z)))
 assert np.isfinite(score).all()
 pred[name]=score
out=[]
for k,t in slices(s,True):
 d=t[t.influence!=0];y=d.influence.to_numpy()>0
 if len(y)==0:continue
 for name,r in pred.items():
  v=r[d.index];a,h=auc(y,v)
  if name=='basic':a0,h0=a,h
  add=contrast(pd.factorize(d.uid)[0],a-a0,h-h0) if min(y.sum(),(~y).sum())>=5 else {}
  out.append(dict(group=k,model=name,n=len(y),left=sum(y),correct=sum((v>=0)==y),auc=a,**add,**{'grade_'+j:value for j,value in test(d,(v>=0)*d.left_gain).items()}))
o=pd.DataFrame(out);o['holm']=holm(o.p);o['grade_holm']=holm(o.grade_p)
save(o,'influence_test.csv');save(fits,'influence_fits.csv')
np.savez_compressed('influence_weights.npz',**state)
save(pd.concat([s[['id','uid','mode','kind','influence','frac_diff']],pd.DataFrame(pred)],axis=1),'influence_scores.csv')
print(o[o.group=='conflict'][['model','n','correct','auc','delta','p','holm']].round(5).to_string(index=False))
