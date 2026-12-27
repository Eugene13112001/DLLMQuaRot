import csv,sys,numpy as np
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest
def read(n):
 with open(n+'.csv') as h:return list(csv.DictReader(h))
def save(n,b):
 with open(n+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=b[0]);w.writeheader();w.writerows(b)
def mean(v):
 w=np.array(v);return np.nanmean(w) if np.isfinite(w).any() else np.nan
def group(b,keys):
 z=defaultdict(list)
 for r in b:z[tuple(r[k] for k in keys)].append(r)
 return z
def combine(name,vals):
 data=read(name)
 keys=['source','target','model','group']+(['policy'] if name=='select' else [])
 base=keys+['seed']
 totals=[]
 for v,b in group(data,base).items():
  cv=[r for r in b if r['run'].startswith('cv')]
  if len(cv)!=5:continue
  t=dict(zip(base,v));t.update(run='oof',n=sum(int(r['n']) for r in cv))
  for col in vals:
   w=[float(r[col]) for r in cv];t[col]=sum(w) if col in 'swaps pure mixed pure_fixed mixed_fixed lost neutral net'.split() else mean(w)
  if name=='select':
   t['coverage']=100*t['swaps']/t['n'];t['pp']=100*t['net']/t['n']
  totals.append(t)
 if totals:save('oof_'+name,totals)
 ans=[]
 for v,b in group([r for r in data if not r['run'].startswith('cv')]+totals,['run']+keys).items():
  assert len(b)==3
  t=dict(zip(['run']+keys,v));t['n']=b[0]['n']
  for col in vals:
   w=np.array([float(r[col]) for r in b]);w=w[np.isfinite(w)]
   t[col]=mean(w);t[col+'_sd']=np.std(w,ddof=1) if len(w)>1 else np.nan
   if col in ['auc','net']:
    t[col+'_min']=min(w,default=np.nan);t[col+'_max']=max(w,default=np.nan)
  if name=='scores':t['gap']=t['train_auc']-t['auc']
  ans.append(t)
 save('avg_'+name,ans)
 return [r for r in ans if r['group']=='gate']
A=combine('scores','train_auc auc pure_auc mixed_auc macro_auc brier'.split())
B=combine('select','swaps coverage pure mixed pure_fixed mixed_fixed lost neutral net pp macro_pp'.split())
for run in ('main','oof','code','math'):
 print(run)
 for s in ('Q','K','both'):
  for t in 'QK':
   z=[r for r in A if r['run']==run and r['source']==s and r['target']==t]
   print(s,t,' '.join('%.3f'%r['auc'] for r in z))
if 'final' not in sys.argv:sys.exit(0)
assert len(A)==144 and len(B)==864
for r in read('select'):
 assert int(r['net'])==int(r['pure_fixed'])+int(r['mixed_fixed'])-int(r['lost'])
 assert int(r['swaps'])==int(r['net'])+2*int(r['lost'])+int(r['neutral'])
verify=read('verification')
assert len(verify)==864 and max(float(r['max_err']) for r in verify)<1e-5
data=read('task_select')
for r in data:
 if r['run'].startswith('cv'):r['run']='oof'
keys=['run','source','target','model','policy']
summary=[];rng=np.random.default_rng(7301)
for v,b in group([r for r in data if r['group']=='gate'],keys).items():
 ds=[]
 for uid,rr in group(b,['uid']).items():
  assert len(rr)==3
  ds.append(mean([float(r['pp']) for r in rr]))
 ds=np.array(ds);n=sum(ds!=0);lo,hi=np.percentile(rng.choice(ds,(5000,len(ds))).mean(1),[2.5,97.5])
 pv=binomtest(sum(ds>0),n).pvalue if n else 1.
 summary.append(dict(**dict(zip(keys,v)),tasks=len(ds),macro_pp=ds.mean(),lo=lo,hi=hi,wins=sum(ds>0),losses=sum(ds<0),p_sign=pv,holm=1.))
for run in ['oof','main','code','math']:
 test=sorted([r for r in summary if r['run']==run],key=lambda r:r['p_sign'])
 assert len(test)==216
 q=0
 for i,r in enumerate(test):
  q=max(q,min(1,(len(test)-i)*r['p_sign']));r['holm']=q
 print(run,'Holm positive',sum(r['holm']<.05 and r['wins']>r['losses'] and r['macro_pp']>0 for r in test))
save('task_tests',summary)
for run in ['oof','main','code','math']:
 for s in ['Q','K','both']:
  for c in 'ABCDEF':
   for k in ['p50','p60','train1','train5','train10','train20']:
    sub=[r for r in B if (r['run'],r['source'],r['model'],r['policy'])==(run,s,c,k)]
    if min(r['net_min'] for r in sub)>0:print('positive all',run,s,c,k,[r['net'] for r in sub])
