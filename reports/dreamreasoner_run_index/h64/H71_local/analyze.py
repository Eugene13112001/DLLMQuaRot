import numpy as np,csv,json,sys
from scipy.stats import rankdata,binomtest
a=np.genfromtxt('events.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
u=a['uid'];g=a['group']=='gate';m=a['mode'];y=a['second']==1;L=a['label'];stable=L=='stable'
F=json.load(open('folds.json'));f=np.array([F[v] for v in u]);code=a['ds']=='code'
S=['Q','K','both'];C='ABCDEF'
rng=np.random.default_rng(71001)
def save(name,rows):
 with open(name+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def auc(y,x):
 n=sum(y)
 if n==0 or n==len(y):return np.nan
 return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def diagnostic(t,p):
 active=y[t]|stable[t];v=p[active];b=y[t][active]
 return dict(n=len(t),active=len(v),auc=auc(b,v),brier=np.mean((b-v)**2),acc=np.mean((v>.5)==b),pure_auc=subset(t,p,'pure'),mixed_auc=subset(t,p,'mixed'))
def subset(t,p,l):
 z=stable[t]|((L[t]==l)&y[t]);return auc(y[t][z],p[z])
def stats(t,w):
 fix=y[t]&w;lost=stable[t]&w;d=int(fix.sum()-lost.sum())
 return dict(n=len(t),base=int(stable[t].sum()),swaps=int(w.sum()),coverage=100*w.mean(),pure=int((L[t]=='pure').sum()),pure_fixed=int((fix&(L[t]=='pure')).sum()),mixed=int((L[t]=='mixed').sum()),mixed_fixed=int((fix&(L[t]=='mixed')).sum()),lost=int(lost.sum()),neutral=int((w&~(fix|lost)).sum()),net=d,pp=100*d/len(t))
rows=[];details=[];fit=[];cut=[];risks=[]
rates=[1,5,10,20]
for tag,nk in [('h70',6),('domain',2)]:
 z=np.load(tag+'.npz');P=z['pred'];aux=z['mix']
 for j,s in enumerate(S):
  for r,c in enumerate(C):
   p=P[j,r];pol={f'p{b}':p>b/100 for b in [50,55,60,65,70,75,80,90,95]}
   for b in rates:pol['train'+str(b)]=np.zeros(len(u),bool)
   for k in range(nk):
    key=f'{s}_{k}';tr=z[key+'_ix'];v=z[key+'_'+c][:,0];test=(f==k if nk==6 else code!=(k==0))
    head=dict(run=tag,source=s,model=c,fold=k)
    for b in rates:
     th=float(np.quantile(v,1-b/100))
     pol['train'+str(b)][test]=p[test]>th
     cut.append(dict(**head,rate=b,threshold=th))
    for target in ['Q','K']:
     ti=np.flatnonzero(g&test&(m==target))
     if len(ti):
      res=diagnostic(ti,p[ti]);train=diagnostic(tr,v)
      fit.append(dict(**head,target=target,**{'train_'+k1:v1 for k1,v1 in train.items()},**{'test_'+k1:v1 for k1,v1 in res.items()}))
   for target in ['Q','K']:
    for part,mask in ([('oof',f!=5),('val',f==5),('all',f>=0)] if nk==6 else [('code_to_math',~code),('math_to_code',code)]):
     for group,gate in [('gate',g),('extra',~g)]:
      t=np.flatnonzero(mask&gate&(m==target))
      task=[np.flatnonzero(u[t]==uid) for uid in sorted(set(u[t]))]
      base=dict(run=tag,source=s,target=target,model=c,part=part,group=group)
      if c=='F':
       risks.append(dict(**base,mixed_auc=auc(L[t]=='mixed',aux[j,t])))
      decisions={key:w[t] for key,w in pol.items()}
      for b in rates:
       w=np.zeros(len(t),bool);w[np.argsort(-p[t],kind='stable')[:round(len(t)*b/100)]]=True
       decisions['top'+str(b)]=w
       if part=='val':
        cal=(f!=5)&g&((s=='both')|(m==s))
        th=float(np.quantile(p[cal],1-b/100))
        decisions['oof'+str(b)]=p[t]>th
        if gate is g and target=='Q':cut.append(dict(run='oof_cal',source=s,model=c,fold=5,rate=b,threshold=th))
      boot=rng.integers(len(task),size=(5000,len(task)))
      for name,w in decisions.items():
       h=dict(**base,policy=name);summary=stats(t,w)
       ds=[]
       for ix in task:
        stat=stats(t[ix],w[ix]);ds.append(stat['pp'])
        if part!='all':details.append(dict(**h,uid=u[t[ix[0]]],**stat))
       ds=np.array(ds);lo,hi=np.percentile(ds[boot].mean(1),[2.5,97.5])
       n=sum(ds!=0);pv=binomtest(sum(ds>0),n).pvalue if n else 1.
       rows.append(dict(**h,**summary,tasks=len(ds),macro=ds.mean(),lo=lo,hi=hi,wins=sum(ds>0),losses=sum(ds<0),p_sign=pv,holm=''))
 print(tag,len(rows),flush=True)
for part in ['oof','code_to_math','math_to_code']:
 tests=sorted([x for x in rows if x['part']==part and x['group']=='gate'],key=lambda x:x['p_sign'])
 v=0
 for i,x in enumerate(tests):
  v=max(v,min(1,x['p_sign']*(len(tests)-i)));x['holm']=v
for n,b in [('metrics',rows),('per_task',details),('overfit',fit),('thresholds',cut),('risk',risks)]:save(n,b)

