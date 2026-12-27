from learn import *
from scipy.stats import rankdata
import scipy
start=time.time()
print('scipy',scipy.__version__)
L=a['label'];Y=y==1;active=Y|stable
def auc(z,p):
 n=z.sum()
 if n==0 or n==len(z):return np.nan
 return (rankdata(p)[z].sum()-n*(n+1)/2)/(n*(len(z)-n))
def metrics(i,p):
 out={}
 for name,keep in [('auc',active[i]),('pure_auc',stable[i]|(Y[i]&(L[i]=='pure'))),('mixed_auc',stable[i]|(Y[i]&(L[i]=='mixed')))]:
  out[name]=auc(Y[i][keep],p[keep])
 sel=active[i];out['active']=sel.sum();out['brier']=((p[sel]-Y[i][sel])**2).mean()
 return out
def stats(i,w):
 fixed=w&Y[i];lost=w&stable[i];net=int(fixed.sum()-lost.sum())
 return dict(n=len(i),base=stable[i].sum(),swaps=w.sum(),coverage=100*w.mean(),pure=(L[i]=='pure').sum(),mixed=(L[i]=='mixed').sum(),pure_fixed=(fixed&(L[i]=='pure')).sum(),mixed_fixed=(fixed&(L[i]=='mixed')).sum(),lost=lost.sum(),neutral=(w&~active[i]).sum(),net=net,pp=100*net/len(i))
def write(name,items):
 with open(name+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=items[0]);w.writeheader();w.writerows(items)
me=[];pol=[];by=[];check=[];history=[];splits=[]
for count,(seed,task,n,ids,s) in enumerate(plans(),1):
 name=f'{task}_{seed}_{n}_{s}';file=Path('runs')/(name+'.pt')
 while not file.exists():
  if 'Error' in Path('learn.log').read_text() or time.time()-start>3600:raise RuntimeError(name)
  time.sleep(2)
 z0=t.load(file,weights_only=True,map_location='cpu')
 tr=z0['train'].numpy();te=z0['test'].numpy()
 assert ids==z0['ids'] and not set(u[tr])&set(u[te])
 assert np.all((f[tr]!=5)&g[tr]) and (s=='both' or np.all(m[tr]==s))
 assert np.array_equal(tr,np.flatnonzero(g&np.isin(u,ids)&((s=='both')|(m==s))))
 assert np.array_equal(te,np.flatnonzero((f==5) if task=='main' else ((a['ds']=='code')==(task=='math'))))
 head=dict(run=task,seed=seed,size=n,source=s)
 splits.append(dict(**head,assigned=' '.join(ids),used=' '.join(sorted(set(u[tr]))),test_ids=' '.join(sorted(set(u[te]))),train_n=len(tr),test_n=len(te)))
 for c in C:
  model=z0['models'][c];net=create(c);net.load_state_dict(model['state']);net.eval()
  assert np.isfinite(model['losses']).all()
  for ep,l in enumerate(model['losses'],1):history.append(dict(**head,model=c,epoch=ep,loss=l))
  with t.inference_mode():
   for part,ii in [('test',te),('train',tr)]:
    pred=net(((inputs[c][ii]-model['mu'])/model['sd']).clamp_(-6,6)).sigmoid()
    err=(pred-model[part]).abs().max().item()
    assert err<1e-5
    check.append(dict(**head,model=c,part=part,n=len(ii),max_err=err))
  tp=model['train'][:,0].numpy();pr=model['test'][:,0].numpy()
  train={'train_'+k:v for k,v in metrics(tr,tp).items()}
  thresholds={'p50':.5,'p60':.6,**{'train'+str(b):np.quantile(tp,1-b/100) for b in [1,5,10,20]}}
  for target in ['Q','K']:
   for group,isgate in [('gate',True),('extra',False)]:
    sub=(m[te]==target)&(g[te]==isgate);i=te[sub];p=pr[sub]
    if not len(i):continue
    h=dict(**head,model=c,target=target,group=group)
    tasks=[np.flatnonzero(u[i]==uid) for uid in sorted(set(u[i]))]
    ma=[auc(Y[i[q]][active[i[q]]],p[q][active[i[q]]]) for q in tasks]
    me.append(dict(**h,**train,n=len(i),**metrics(i,p),macro_auc=np.nanmean(ma) if np.isfinite(ma).any() else np.nan,mixed_head=auc(L[i]=='mixed',model['test'][sub,1].numpy()) if c=='F' else np.nan))
    for label,th in thresholds.items():
     w=p>th;d=[]
     for ix in tasks:
      ss=stats(i[ix],w[ix]);d.append(ss['pp'])
      by.append(dict(**h,policy=label,uid=u[i[ix[0]]],**ss))
     pol.append(dict(**h,policy=label,threshold=th,**stats(i,w),macro_pp=np.mean(d)))
 if count%6==0 or count==1:
  print(count,name,'verified',round(time.time()-start,1),flush=True)
  for key,b in [('scores',me),('select',pol),('verification',check),('splits',splits)]:write(key,b)
write('task_select',by);write('history',history)
print('COMPLETE',len(check),len(pol))
