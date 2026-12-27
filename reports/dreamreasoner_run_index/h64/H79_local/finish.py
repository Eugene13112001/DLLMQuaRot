from train import *
import math,hashlib,zipfile,shutil,platform,scipy
from scipy.stats import binomtest
M,T,S=[np.load('direct_'+f+'.npz') for f in ['models','masks','scores']]
audit=[];full={};plan=[];checks=[]
for k in S.files:
 target,feat,src=k.rsplit('_',2)
 z=Z[:,:,:11] if feat=='snapshot' else Z
 dx=z[:,0]-z[:,1];y=targets(target);d=y[:,0]-y[:,1]
 base=(d!=0)&((src=='all')|(m==src))
 full[k]=fit(np.r_[dx[base],-dx[base]],np.r_[d[base]>0,d[base]<0],np.tile(u[base],2))
 for i in range(10):
  f=split(7901+i)
  for h in range(5):
   name=f'{k}_{7901+i}_{h}';te=f==h
   assert np.array_equal(T[name],base&~te) and not set(u[T[name]])&set(u[te])
   err=max(abs(predict(M[name],dx[te])-S[k][i,te]));assert err<1e-10
   audit.append(dict(name=name,error=err))
assert len(audit)==600 and len(read('verified'))==912
save('direct_verified',audit);np.savez_compressed('direct_refit.npz',**full)
P=np.load('predictions.npz')
for target in ['changed','final_change']:
 y=targets(target);d=y[:,0]-y[:,1]
 for mode,j in modes():
  for cat,c in subsets():
   a=j&c;n=int(a.sum());v=int((a&(d!=0)).sum())
   for g in [50,100,200]:
    plan.append(dict(target=target,mode=mode,cat=cat,n=n,active=v,goal=g,extra=math.ceil((g-v)*n/v) if v else 'NA',extra_unfiltered=math.ceil((g-v)*int(j.sum())/v) if v else 'NA'))
   for method in ['risk','direct']:
    key=target+'_history_all';pr=P[key+'_100_mean']
    b=pr[:,0]>pr[:,1] if method=='risk' else S[key].mean(0)>.5
    i=a&(d!=0);cold=np.where(b,y[:,1],y[:,0]);hot=np.where(b,y[:,0],y[:,1])
    win=int((i&b&(d>0)).sum());loss=int((i&b&(d<0)).sum())
    checks.append(dict(target=target,mode=mode,cat=cat,method=method,n=n,stable_retained=(cold[a]==0).sum(),unstable_retained=(hot[a]==0).sum(),wins_vs_A=win,losses_vs_A=loss,task_count=len(set(u[i])),n_active=i.sum(),p_exact=binomtest(win,win+loss).pvalue if win+loss and len(set(u[i]))==i.sum() else 'NA'))
save('training_plan',plan);save('retention',checks)
print([r for r in checks if r['mode']==r['cat']=='all'])
print([r for r in plan if r['cat']=='all' and r['goal']==100])
print('shared',sum(col('shared')>0),sum(col('diff')>0),np.unique(ds,return_counts=True))
print('answers',sum(answer>0),sum(answer<0))
print('env',platform.python_version(),scipy.__version__,np.__version__)

