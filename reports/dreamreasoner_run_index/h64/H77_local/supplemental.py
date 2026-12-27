from train import *
import train
from collections import Counter
T=read('traces');print(len(T),sum(int(r['gate']) for r in T),sum(int(r['valid']) for r in T),sum(int(r['breaks']) for r in T),len(set(r['sha'] for r in T)))
R=train.R=read('events');k=col('kind',str);m=col('mode',str);u=col('uid',str)
seen=set();inv=[];keep=[]
for r in T:
 reason='duplicate' if r['sha'] in seen else 'H17_source' if r['kind']=='H31' and r['key'].startswith('source/') and not r['key'].endswith('_control') else 'ok'
 seen.add(r['sha']);inv.append(dict(key=r['key'],kind=r['kind'],status=reason));keep.append(reason=='ok')
save('inventory',inv)
keep=np.repeat(keep,[int(r['gate']) for r in T]);u=np.array([v.replace('source/','') for v in u]);print('included',keep.sum())
w=np.load('models.npz');features=json.loads(Path('names.json').read_text())['history']
x=np.column_stack([np.log1p(col('block')) if n=='logdepth' else col(n) for n in features])
fm=json.loads(Path('folds.json').read_text())['H35'];f=np.array([fm.get(i,0) for i in u])
eligible=(col('remaining')>=4)&keep
y=col('rate')>=.5;pure=col('pure');rank=col('rank');ma=col('mae');rate=col('rate')
out=[];pred={}
for src in ['both','Q','K']:
 p=np.full(len(R),np.nan)
 for i in range(5):
  j=(f==i)&eligible&~np.isin(k,['H35','H64'])
  p[j]=predict(w['impact_history_cv_'+src+'_'+str(i)],x[j])
 pred[src]=p
 for ds in sorted(set(k)-{'H35','H64'}):
  for mode in sorted(set(m[k==ds])):
   for cat,z in [('all',eligible),('Pure',pure==1),('Mixed',pure==0)]:
    j=(k==ds)&(m==mode)&eligible&z
    if not j.any():continue
    out.append(dict(kind=ds,mode=mode,source=src,cat=cat,n=j.sum(),tokens=rate[j].mean(),conf=ma[j].mean(),rank=rank[j&(rank>=0)].mean(),high=y[j].mean(),auc=auc(y[j],p[j])))
save('extra',out);np.savez_compressed('extra_scores.npz',**pred)
for r in out:
 if r['source']=='both' and r['cat']=='all':print(r['kind'],r['mode'],r['n'],round(r['auc'],3))
