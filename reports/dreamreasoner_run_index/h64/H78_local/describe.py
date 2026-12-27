from common import *
import common
from scipy.stats import mannwhitneyu,spearmanr
from collections import defaultdict
T=read('traces');R=common.R=read('events')
tid=col('tid',int);ids=np.unique(tid);n=tid.max()+1
M=col('mode',str);K=col('kind',str);A=col('action',str);P=col('pure');flip=col('flip');D=col('block');left=col('left');Y=col('effect')
vals={name:col(name) for name in ['delta','changed','delay','next_pick','final_change','changes']}
valid=A!='third';assert (vals['delay'][valid]>=1).all()
L=np.zeros(n);term=np.zeros(n);O={}
for r in T:
 i=int(r['tid']);L[i]=int(r['length']);term[i]=int(r['terminal']);O[i]=r
def count(mask,y=None):
 return np.bincount(tid[mask],weights=y[mask] if y is not None else None,minlength=n)
def groups(j):
 return dict(all=j,Same=j&(flip==0),Pure=j&(P==1),Mixed=j&(P==0))
def describe(j):
 d=vals['delay'][j]
 return dict(n=j.sum(),tasks=len(np.unique(tid[j])),**{name:y[j].mean() for name,y in vals.items()},median=np.median(d),p90=np.percentile(d,90),p3=np.mean(d<=3))
def compare(a,b,y):
 c=count(a);h=count(b);z=(c*h)>0
 low=count(a,y)[z]/c[z];high=count(b,y)[z]/h[z];diff=high-low
 lo,hi=ci(diff)
 return dict(tasks=z.sum(),first=low.mean(),second=high.mean(),delta=diff.mean(),lo=lo,hi=hi)
summary=[];contrast=[];length=[];traces=[];corr=[];G=[];matched=[]
for ds in sorted(set(K)):
 for t in sorted(set(M[K==ds])):
  base=(K==ds)&(M==t)&valid
  for action,j in [('all',base),('A',base&(A=='A')),('B',base&(A=='B'))]:
   for cat,g in groups(j).items():
    if not g.any():continue
    head=dict(kind=ds,mode=t,action=action,cat=cat)
    summary.append(dict(**head,**describe(g)))
    for dim,x in [('depth',D),('length',L[tid]-1)]:
     for low,high in [(0,4096),(4096,8192),(8192,16384),(16384,100000)]:
      w=g&(x>=low)&(x<high)
      if w.any():length.append(dict(**head,dim=dim,start=low,**describe(w)))
  if ds not in ('H35','H64','Rank'):continue
  for action,j in [('all',base),('A',base&(A=='A'))]:
   masks=groups(j)
   for c,d in [('Same','Pure'),('Pure','Mixed'),('Same','Mixed')]:
    a=masks[c];b=masks[d]
    if not (a.any() and b.any()):continue
    for name,y in vals.items():
     contrast.append(dict(kind=ds,mode=t,action=action,test=c+'_'+d,metric=name,**compare(a,b,y)))
    buckets=defaultdict(list)
    for i in np.flatnonzero(a|b):buckets[tid[i],left[i]].append(i)
    scores=defaultdict(list)
    for (task,_),ii in buckets.items():
     if a[ii].any() and b[ii].any():
      scores[task].append([y[ii][b[ii]].mean()-y[ii][a[ii]].mean() for y in vals.values()])
    if scores:
     v=np.array([np.mean(z,axis=0) for z in scores.values()])
     for name,diff in zip(vals,v.T):
      lo,hi=ci(diff);matched.append(dict(kind=ds,mode=t,action=action,test=c+'_'+d,metric=name,tasks=len(diff),delta=diff.mean(),lo=lo,hi=hi))
  for cat,j in groups(base).items():
   h=count(j)
   for name,y in vals.items():
    avg=count(j,y)/h.clip(1)
    for scope in (['all','no_loop'] if ds=='H35' else ['all']):
     elig=(h>0)&((scope=='all')|(term==0));ee=elig&(L>=8192)
     if elig.sum()>3:
      r,p=spearmanr(L[elig],avg[elig]);corr.append(dict(kind=ds,mode=t,cat=cat,metric=name,scope=scope,tasks=elig.sum(),rho=r,p=p))
     a=j&(D<4096)&ee[tid];b=j&(D>=4096)&(D<8192)&ee[tid]
     if (count(a)*count(b)).any():contrast.append(dict(kind=ds,mode=t,action=scope,test='depth_'+cat,metric=name,**compare(a,b,y)))
   if ds!='H35':continue
   for i in np.flatnonzero(h):
    r=O[i];traces.append(dict(mode=t,cat=cat,uid=r['uid'],ds=r['ds'],control=int(r['control']),h17=int(r['h17']),length=L[i],**describe(j&(tid==i))))
for t in 'QK':
 for cat in ['all','Same','Pure','Mixed']:
  for control in [0,1]:
   for var in ['delta','changed','delay','next_pick','final_change']:
    a,b=[np.array([r[var] for r in traces if r['mode']==t and r['cat']==cat and r['control']==control and (r['h17']!=control)==diff]) for diff in [True,False]]
    if not len(a) or not len(b):continue
    G.append(dict(mode=t,cat=cat,test='fixed' if not control else 'spoiled',metric=var,n=len(a),baseline=len(b),changed=a.mean(),reference=b.mean(),delta=a.mean()-b.mean(),p=mannwhitneyu(a,b,method='asymptotic').pvalue))
for arr in [G,corr]:
 v=0
 for i,r in enumerate(sorted(arr,key=lambda r:r['p'])):
  v=max(v,min(1,r['p']*(len(arr)-i)));r['holm']=v
for name,r in [('ABC',summary),('D',contrast),('matched',matched),('length',length),('correlations',corr),('per_task',traces),('G',G)]:save(name,r)
print(len(G),min(r['holm'] for r in G))
