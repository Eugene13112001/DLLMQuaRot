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
h,z=features()
for idx,(run,s,tr,te) in enumerate(plans(),1):
 p=Path('runs')/f'{run}_{s}.pt'
 while not p.exists():
  if 'Error' in Path('learn.log').read_text() or time.time()-start>3600:raise RuntimeError(p)
  time.sleep(2)
 pack=t.load(p,weights_only=True,map_location='cpu')
 assert np.array_equal(pack['train'].numpy(),tr) and np.array_equal(pack['test'].numpy(),te)
 assert not set(u[tr])&set(u[te])
 assert all(t.equal(b,v) for b,v in zip(norm(h,z,tr),pack['norm']))
 A=apply(h,z,tr,pack['norm']);B=apply(h,z,te,pack['norm'])
 splits.append(dict(run=run,source=s,train_ids=' '.join(sorted(set(u[tr]))),test_ids=' '.join(sorted(set(u[te]))),train_n=len(tr),test_n=len(te)))
 for name,model in pack['models'].items():
  seed,c=name.split('_');net=Rank(c);net.load_state_dict(model['state']);net.eval()
  head=dict(run=run,source=s,seed=seed,model=c)
  for ep,l in enumerate(model['losses'],1):history.append(dict(**head,epoch=ep,loss=l))
  with t.inference_mode():
   for part,b in [('train',A),('test',B)]:
    pr=net(*b).sigmoid();err=(pr-model[part]).abs().max().item()
    assert err<1e-5
    anti=0.
    if c=='D':
     rev=b[1].view(-1,2,4096)[:128].flip(1).flatten(0,1)
     anti=(net(None,rev,None).sigmoid()+pr[:128]-1).abs().max().item()
     assert anti<1e-5
    check.append(dict(**head,part=part,params=sum(v.numel() for v in net.parameters()),max_err=err,anti_error=anti))
  tp=model['train'].numpy();pr=model['test'].numpy()
  train={'train_'+k:v for k,v in metrics(tr,tp).items()}
  thresholds={'p50':.5,'p60':.6,**{'train'+str(b):np.quantile(tp,1-b/100) for b in [1,5,10,20]}}
  for target in ['Q','K']:
   for group,isgate in [('gate',True),('extra',False)]:
    sub=(m[te]==target)&(g[te]==isgate);i=te[sub];p=pr[sub]
    if not len(i):continue
    ht=dict(**head,target=target,group=group)
    tasks=[np.flatnonzero(u[i]==uid) for uid in sorted(set(u[i]))]
    ma=[auc(Y[i[q]][active[i[q]]],p[q][active[i[q]]]) for q in tasks]
    me.append(dict(**ht,**train,n=len(i),**metrics(i,p),macro_auc=np.nanmean(ma) if np.isfinite(ma).any() else np.nan))
    for label,th in thresholds.items():
     w=p>th;d=[]
     for ix in tasks:
      ss=stats(i[ix],w[ix]);d.append(ss['pp'])
      by.append(dict(**ht,policy=label,uid=u[i[ix[0]]],**ss))
     pol.append(dict(**ht,policy=label,threshold=th,**stats(i,w),macro_pp=np.mean(d)))
 del A,B
 print(idx,run,s,round(time.time()-start,1),flush=True)
 for key,b in [('scores',me),('select',pol),('verification',check),('splits',splits)]:write(key,b)
write('task_select',by);write('history',history)
print('COMPLETE',len(check),len(pol))
