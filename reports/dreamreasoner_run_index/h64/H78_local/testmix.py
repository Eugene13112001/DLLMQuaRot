from common import *
import common
R=common.R=list(csv.DictReader(open('events.csv')))[:40878]
tid=col('tid',int);left=col('left');pure=col('pure');action=col('action',str);y=col('changed');rng=np.random.default_rng(7803)
rr=[]
for g in ['H35','H64']:
 for t in 'QK':
  j=(col('kind',str)==g)&(col('mode',str)==t)&(action=='A')
  a=[]
  for i in np.unique(tid[j]):
   d=[]
   for n in np.unique(left[j&(tid==i)]):
    z=j&(tid==i)&(left==n)
    if (z&(pure==1)).any() and (z&(pure==0)).any():d.append(y[z&(pure==0)].mean()-y[z&(pure==1)].mean())
   if d:a.append(np.mean(d))
  a=np.array(a);p=(1+sum(np.count_nonzero(abs((rng.choice([-1,1],(2000,len(a)))*a).mean(1))>=abs(a.mean())-1e-12) for _ in range(50)))/100001
  rr.append(dict(dataset=g,mode=t,tasks=len(a),delta=a.mean(),p=p))
v=0
for i,r in enumerate(sorted(rr,key=lambda r:r['p'])):
 v=max(v,min(1,r['p']*(len(rr)-i)));r['holm']=v
save('mixed_test',rr);print(rr)
