import numpy as np,csv,sys
from collections import defaultdict
from pathlib import Path
full='final' in sys.argv
def read(n):
 with open(n+'.csv') as h:return list(csv.DictReader(h))
def save(n,b):
 with open(n+'.csv','w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=b[0]);w.writeheader();w.writerows(b)
def reduce(file,out,cols):
 data=read(file);rows=[];groups=defaultdict(list)
 keys=['run','source','target','model','group','size']+(['policy'] if file=='select' else [])
 for b in data:groups[tuple(b[k] for k in keys)].append(b)
 for name,b in groups.items():
  if full:assert len(b)==len(set(r['seed'] for r in b))==3
  row=dict(zip(keys,name));row['seeds']=len(b)
  for col in cols.split():
   v=np.array([float(i[col]) for i in b]);v=v[np.isfinite(v)]
   for suf,fn in [('',np.mean),('_min',np.min),('_max',np.max),('_sd',lambda w:np.std(w,ddof=1) if len(w)>1 else np.nan)]:
    row[col+suf]=fn(v) if len(v) else np.nan
  if file=='scores':row['gap']=row['train_auc']-row['auc']
  else:row['positive_seeds']=sum(float(i['net'])>0 for i in b)
  rows.append(row)
 save(out,rows)
 return [r for r in rows if r['group']=='gate']
A=reduce('scores','curves','train_auc auc pure_auc mixed_auc macro_auc brier mixed_head')
B=reduce('select','policies','swaps coverage pure_fixed mixed_fixed lost neutral net pp macro_pp')
for t in 'QK':
 for c in 'ABCDEF':
  z=[r for r in A if r['source']==r['target']==t and r['model']==c and r['run']=='main']
  print(t,c,' '.join('%s %.3f/%.3f'%(r['size'],r['train_auc'],r['auc']) for r in z))
if full:
 assert len(read('verification'))==1296 and max(float(r['max_err']) for r in read('verification'))<1e-5
 assert len(read('scores'))==2592 and len(read('select'))==15552
 for r in read('select'):
  assert int(r['net'])==int(r['pure_fixed'])+int(r['mixed_fixed'])-int(r['lost'])
  assert int(r['swaps'])==int(r['net'])+2*int(r['lost'])+int(r['neutral'])
 print('Source Target Model AUC min max pure mixed')
 for r in A:
  if r['size'] in ['23','13','10'] and (r['run']=='main' or r['model'] in 'AB'):
   print(r['run'],r['source'],r['target'],r['model'],*[round(r[k],3) for k in ['auc','auc_min','auc_max','pure_auc','mixed_auc']])
 print('net for main at 23 tasks')
 for s in ['Q','K','both']:
  for t in 'QK':
   for c in 'ABCDEF':
    z=[r for r in B if r['size']=='23' and r['source']==s and r['target']==t and r['model']==c]
    print(s,t,c,*['%.1f'%r['net'] for r in z])
 print('same positive across all seeds and both targets at size 23')
 pool=[r for r in B if r['size']=='23' and r['positive_seeds']==3]
 for r in pool:
  if any(all(r[k]==i[k] for k in ['source','model','policy']) and i['target']!=r['target'] for i in pool):print(r['source'],r['model'],r['policy'],r['target'],r['net'])
