import numpy as np,csv,json,gzip
from pathlib import Path
from scipy.stats import binomtest,rankdata
a=np.genfromtxt('events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];m=a['mode'];y=a['second'];L=a['label'];stable=L=='stable'
F=json.load(open('folds.json'));fold=np.array([F[v] for v in u])
S=['Q','K','both'];C=list('ABCDEF')
P={(s,c):np.full(len(a),np.nan) for s in S for c in C}
aux={s:np.full(len(a),np.nan) for s in S}
with gzip.open('predictions.csv.gz','rt') as h:
 for s,k,c,e,p,b in list(csv.reader(h))[1:]:
  i=int(e);assert np.isnan(P[s,c][i]) and fold[i]==int(k)
  P[s,c][i]=float(p)
  if b:aux[s][i]=float(b)
assert all(np.isfinite(v).all() for v in [*P.values(),*aux.values()])
def save(name,rows):
 with open(name+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rng=np.random.default_rng(7001)
def auc(y,x):
 n=sum(y)
 if n==0 or n==len(y):return np.nan
 return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def stats(t,p):
 switch=p[t]>.5
 correct=np.where(switch,y[t],stable[t])
 fixed=(correct==1)&switch
 return dict(n=len(t),base=int(sum(stable[t])),correct=int(sum(correct)),pct=100*correct.mean(),swaps=sum(switch),pure=sum(L[t]=='pure'),pure_fixed=sum(fixed&(L[t]=='pure')),mixed=sum(L[t]=='mixed'),mixed_fixed=sum(fixed&(L[t]=='mixed')),lost=sum(switch&stable[t]),neutral=sum(switch&~stable[t]&(y[t]==0)),net=sum(correct)-sum(stable[t]),delta_pp=100*(correct.mean()-stable[t].mean()))
rows=[];by=[];risk=[]
for part in ['oof','val','all']:
 for group in ['gate','extra']:
  for target in ['Q','K']:
   sel=(m==target)&(a['group']==group)&(True if part=='all' else ((fold==5)==(part=='val')))
   t=np.where(sel)[0];tasks=[np.where(sel&(u==v))[0] for v in sorted(set(u[t]))]
   for (s,c),p in [(('base','K4V4'),np.zeros(len(u))),*P.items()]:
    header=dict(part=part,group=group,target=target,source=s,model=c)
    ds=[]
    for j in tasks:
     b=stats(j,p);ds.append(b['delta_pp'])
     if part!='all':by.append(dict(**header,uid=u[j[0]],**b))
    ds=np.array(ds);lo,hi=np.percentile(rng.choice(ds,(10000,len(ds))).mean(1),[2.5,97.5])
    n=sum(ds!=0);pv=binomtest(sum(ds>0),n).pvalue if n else 1.
    rows.append(dict(**header,**stats(t,p),tasks=len(ds),macro_pp=ds.mean(),lo=lo,hi=hi,p_sign=pv,holm=''))
    if c=='F':
     r=np.array([auc(L[j]=='mixed',aux[s][j]) for j in tasks])
     risk.append(dict(**header,auc=auc(L[t]=='mixed',aux[s][t]),tasks=sum(np.isfinite(r)),macro_auc=np.nanmean(r) if np.isfinite(r).any() else ''))
tests=sorted([r for r in rows if r['part']=='oof' and r['group']=='gate' and r['model']!='K4V4'],key=lambda r:r['p_sign'])
v=0
for i,r in enumerate(tests):
 v=max(v,min(1,r['p_sign']*(len(tests)-i)));r['holm']=v
save('metrics',rows);save('task_metrics',by);save('mixed_risk',risk)
for r in rows:
 if r['group']=='gate' and (r['part']=='oof' or r['part']=='val' and r['source']=='both'):
  print(*(r[k] for k in ['part','target','source','model','n','correct','pure_fixed','mixed_fixed','lost','net']),*(round(r[k],2) for k in ['macro_pp','lo','hi']))
