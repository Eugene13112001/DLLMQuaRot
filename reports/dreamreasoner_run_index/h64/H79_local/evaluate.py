from train import *
import math
from scipy.stats import binomtest,binom,norm
from collections import Counter
W=np.load('models.npz');P=np.load('predictions.npz');F=np.load('training_masks.npz');full=np.load('refit.npz')
audit=[];splits=read('splits')
for r in splits:
 w=W[r['name']];tr=F[r['name']];te=split(int(r['seed']))==int(r['hold']);z=Z[:,:,:11] if r['feat']=='snapshot' else Z
 assert not set(u[tr])&set(u[te]) and (r['src']=='all' or (m[tr]==r['src']).all())
 err=np.max(abs(score(w,z,te)-P[r['key']][te]));assert err<1e-10
 audit.append(dict(name=r['name'],n=te.sum(),error=err))
for name in full.files:
 target,feat,src=name.rsplit('_',2);z=Z[:,:,:11] if feat=='snapshot' else Z
 err=np.max(abs(full[name]-unit(None,z,targets(target),(m==src)|(src=='all'))));assert err<1e-9
 audit.append(dict(name=name,n=len(u),error=err))
save('verified',audit)
weights={};pred={};direct=[];trainids={};desc=[];choices=[];evals=[];learning=[];power=[]
uid,grp=np.unique(u,return_inverse=True)
rng=np.random.default_rng(79079)
def getci(j,success):
 if not j.any():return np.nan,np.nan
 a=np.bincount(grp[j],minlength=len(uid));b=np.bincount(grp[j],weights=success[j],minlength=len(uid))
 sel=np.flatnonzero(a);ix=rng.choice(sel,(5000,len(sel)));return np.percentile(b[ix].sum(1)/a[ix].sum(1),[2.5,97.5])
for target in ['changed','final_change']:
 y=targets(target);d=y[:,0]-y[:,1];active=d!=0
 for feat,z in [('snapshot',Z[:,:,:11]),('history',Z)]:
  dx=z[:,0]-z[:,1]
  for src in ['all','Q','K']:
   key=target+'_'+feat+'_'+src
   vv=[]
   for seed in range(7901,7911):
    f=split(seed);v=np.zeros(len(u))
    for h in range(5):
     te=f==h;tr=(~te)&active&((src=='all')|(m==src))
     assert not set(u[tr])&set(u[te]) and tr.any()
     name=f'{key}_{seed}_{h}';xx=dx[tr];label=d[tr]>0
     w=fit(np.r_[xx,-xx],np.r_[label,~label],np.tile(u[tr],2))
     weights[name]=w;trainids[name]=tr;v[te]=predict(w,dx[te])
    vv.append(v)
   pred[key]=np.array(vv);p=pred[key].mean(0)
   for t,j in modes():
    for cat,c in subsets():
     ix=j&c&active
     if ix.any():direct.append(dict(target=target,feat=feat,src=src,test=t,cat=cat,n=ix.sum(),right=((p[ix]>.5)==(d[ix]>0)).sum(),auc=auc(d[ix]>0,p[ix])))
 for t,j in modes():
  for cat,c in subsets():
   a=j&c
   if not a.any():continue
   ix=a&active
   desc.append(dict(target=target,mode=t,cat=cat,n=a.sum(),uid=len(set(u[a])),both_stable=(y[a].sum(1)==0).sum(),both_change=(y[a].sum(1)==2).sum(),A_only=sum(d[a]==1),B_only=sum(d[a]==-1),active=ix.sum(),active_uid=len(set(u[ix])),p_sign=binomtest(int((d[a]>0).sum()),int(ix.sum())).pvalue if ix.any() else np.nan))
 for feat in ['snapshot','history']:
  k=target+'_'+feat+'_all'
  probs=P[k+'_100_mean'];v=probs[:,0]-probs[:,1]
  strategies={'risk':v>0,'direct':pred[k].mean(0)>.5}
  if feat=='history':
   strategies.update(alwaysA=np.zeros(len(d),bool),alwaysB=np.ones(len(d),bool),observed_risk=d>0,inverse=d<0)
  for policy,b in strategies.items():
   for t,j in modes():
    for cat,c in subsets():
     if not (j&c).any():continue
     for goal,g in [('unstable',d),('BF',effect),('answer',answer)]:
      ix=j&c&(g!=0)
      if policy in ('observed_risk','inverse'):ix&=active
      if not ix.any():continue
      hit=b==(g>0);lo,hi=getci(ix,hit)
      evals.append(dict(target=target,feat=feat,policy=policy,mode=t,cat=cat,goal=goal,n=ix.sum(),uid=len(set(u[ix])),hits=hit[ix].sum(),B=b[ix].sum(),lo=lo,hi=hi))
  for i,r in enumerate(R):
   choices.append(dict(uid=u[i],mode=m[i],target=target,feature=feat,type78=ty[i],pairtype=ab[i],risk_A=y[i,0],risk_B=y[i,1],p_A=probs[i,0],p_B=probs[i,1],risk_pick='B' if v[i]>0 else 'A',direct_B=pred[k][:,i].mean(),BF=effect[i],answer=answer[i]))
 for frac in [.25,.5,.75,1.]:
  sub=[r for r in read('seeds') if r['target']==target and r['feature']=='history' and r['source']=='all' and r['test']=='all' and float(r['frac'])==frac]
  counts=[int(r['train_uid']) for r in splits if r['target']==target and r['feat']=='history' and r['src']=='all' and float(r['frac'])==frac]
  learning.append(dict(target=target,frac=frac,training_tasks=np.mean(counts),**{f+'_'+metric:fn([float(r[f]) for r in sub]) for f in ['auc_wait','direction','right'] for metric,fn in [('avg',np.mean),('min',min),('max',max)]}))
 for t,j in modes():
  rate=active[j].mean();l,h=binomtest(int(active[j].sum()),int(j.sum())).proportion_ci()
  for alt in [.6,.65,.7]:
   for null in [.5]:
    for alpha in [.05,.025]:
     n=np.arange(1,3000);cut=binom.isf(alpha/2,n,null)+1
     pw=binom.sf(cut-1,n,alt)+binom.cdf(n-cut,n,alt)
     ix=np.flatnonzero(pw>=.8)[0];need=int(n[ix])
     power.append(dict(target=target,mode=t,rate=rate,alt=alt,alpha=alpha,informative=need,power=pw[ix],new_test=math.ceil(need/rate),low=math.ceil(need/h),high=math.ceil(need/l)))
for f,a in [('asymmetry',desc),('direct',direct),('choice',choices),('evaluation',evals),('learning',learning),('power',power)]:save(f,a)
for name,a in [('direct_models',weights),('direct_scores',pred),('direct_masks',trainids)]:np.savez_compressed(name+'.npz',**a)
print(len(weights),len(W.files),len(full.files))

