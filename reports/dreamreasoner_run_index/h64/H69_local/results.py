import numpy as np,csv,gzip,sys
from scipy.stats import rankdata,binomtest
from pathlib import Path
from collections import Counter
O=Path(__file__).resolve().parent
def read(n):
 with (gzip.open if n.endswith('gz') else open)(O/n,'rt') as f:return list(csv.DictReader(f))
def save(n,rows):
 with (O/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
a=np.genfromtxt(O/'events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];tr=a['split']=='train';g=a['group']=='gate';L=a['label'];M=a['mode']
def auc(y,v):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return float((rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def ap(y,v):
 if not y.sum():return np.nan
 j=np.argsort(-v);s=y[j].cumsum();idx=np.r_[np.diff(v[j])!=0,True]
 return (np.diff(np.r_[0,s[idx]])@(s[idx]/np.arange(1,len(y)+1)[idx]))/s[-1]
dsc=[]
for m in ['Q','K']:
 for group in ['gate','extra']:
  for label in ['stable','pure','mixed']:
   i=(M==m)&(a['group']==group)&(L==label)
   r=dict(mode=m,group=group,label=label,n=sum(i),tasks=len(set(u[i])),second=sum(a['second'][i]),only_out=sum((a['tok_out'][i]==1)&(a['tok_in'][i]==0)),only_in=sum((a['tok_out'][i]==0)&(a['tok_in'][i]==1)),both=sum(a['tok_in'][i]*a['tok_out'][i]),ties=sum(a['tie'][i]))
   for f in ['gap','margin','margin_b','entropy','nh','block']:r[f]=np.median(a[f][i])
   dsc.append(r)
   if group=='gate':print(m,label,*list(r.values())[3:12])
save('description.csv',dsc)
p=np.genfromtxt(O/'pred.csv.gz',delimiter=',',names=True,dtype=None,encoding='utf8')
methods=p.dtype.names[5:]
print(p.dtype.names)
rng=np.random.default_rng(69002)
metrics=[];tasks=[];comp=[]
for s in ('Q','K'):
 for name in ('pure','mixed','type','any','pure_all','mixed_all'):
  dat=p[(p['source']==s)&(p['outcome']==name)]
  ids=dat['event'];assert len(ids)==len(set(ids))
  for m in ['Q','K']:
   for part,mask in [('oof',g&tr),('val',g&~tr),('extra',~g&tr),('oof_no_tie',g&tr&(a['tie']==0))]:
    r=dat[(mask&(M==m))[ids]];ev=r['event'];y=r['y'].astype(bool)
    z=dict(source=s,target=m,outcome=name,part=part,n=len(ev),pos=y.sum())
    mt=[]
    for k in sorted(set(u[ev])):
     i=u[ev]==k
     if len(set(y[i]))<2:continue
     vals=[auc(y[i],r[key][i]) for key in methods];mt.append(vals)
     tasks.append(dict(**z,uid=k,task_n=i.sum(),task_pos=y[i].sum(),**dict(zip(methods,vals))))
    if not mt:continue
    mat=np.array(mt);macro=mat.mean(0)
    for j,key in enumerate(methods):
     metrics.append(dict(**z,method=key,tasks=len(mt),auc=auc(y,r[key]),ap=ap(y,r[key]),macro_auc=macro[j],brier=np.mean((r[key]-y)**2)))
     if j>=3 and len(mt)>=5 and part=='oof':
      d=mat[:,j]-mat[:,0];lo,hi=np.percentile(rng.choice(d,(10000,len(d))).mean(1),[2.5,97.5])
      comp.append(dict(**z,method=key,delta=d.mean(),lo=lo,hi=hi,n_tasks=len(d),wins=sum(d>0),p=binomtest(sum(d>0),sum(d!=0)).pvalue if any(d!=0) else 1))
    if part=='oof':print(s,m,name,len(mt),len(y),y.sum(),*(round(x,3) for x in macro))
order=sorted(comp,key=lambda r:r['p']);adj=0
for j,r in enumerate(order):
 adj=max(adj,min(1,r['p']*(len(order)-j)));r['holm']=adj
save('metrics.csv',metrics);save('task_auc.csv',tasks);save('comparisons.csv',comp)
print('holm<.05',sum(r['holm']<.05 for r in comp))
ch=read('channels.csv');models=np.load(O/'models.npz');directions=[]
for label in ['pure','mixed','type','any','pure_all','mixed_all']:
 for view in sorted(set(r['view'] for r in ch)):
  aa,bb=[models[f'{src}_{label}_{view}_effect'] for src in ['Q','K']]
  a1,b1=[np.argsort(-abs(x))[:8] for x in (aa,bb)]
  same=sorted(set(a1)&set(b1));matches=[j for j in same if aa[j]*bb[j]>0]
  cos=aa@bb/(np.linalg.norm(aa)*np.linalg.norm(bb))
  directions.append(dict(outcome=label,view=view,cos=cos,overlap=len(same),same_sign=len(matches),channels=' '.join(map(str,matches))))
save('directions.csv',directions)
