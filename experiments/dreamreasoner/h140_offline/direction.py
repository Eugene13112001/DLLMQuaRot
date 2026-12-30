"""Signed versus unsigned, and Q versus K on matched tasks."""
from local import *
rng=np.random.default_rng(14004)
u=pd.read_csv('task_metrics.csv.gz')
u=u[(u.src=='H82') & (u.slice=='main')].copy()
rows=[]
for (method,kind,l),g in u.groupby(['scheme','kind','layer']):
 family=method+'_'+('any' if kind=='all' else 'split')
 for m,b in g.groupby('mode'):
  def add(endpoint,x):
   rows.append(dict(scheme=method,kind=kind,layer=l,mode=m,endpoint=endpoint,family=endpoint+'_'+family,**mean_test(x,rng)))
  add('signed_minus_abs',b.direction-b.absolute)
  add('full_minus_reversed',b.full-b.reverse)
  add('residual_r',b.residual_r)
  add('mse_reduction',b.mse_base-b.mse_full)
  add('above_chance',b.direction-.5)
 m='Q-K'
 pivot=g.pivot(index='uid',columns='mode',values='gain').dropna()
 add('gain_difference',pivot.Q-pivot.K)
for (kind,l,m),g in u.groupby(['kind','layer','mode']):
 p=g.pivot(index='uid',columns='scheme',values='full')
 assert p.notna().all().all()
 rows.append(dict(scheme='transfer',kind=kind,layer=l,mode=m,endpoint='transfer_minus_within',
   family='transfer_minus_within_'+('any' if kind=='all' else 'split'),**mean_test(p.transfer-p.within,rng)))
t=holm(pd.DataFrame(rows))
save(t,'direction_tests.csv')
for endpoint in ['signed_minus_abs','above_chance','mse_reduction','residual_r','gain_difference']:
 b=t[(t.scheme=='pooled') & (t.kind!='all') & (t.endpoint==endpoint)]
 print(endpoint,b[b.holm<.05][['kind','layer','mode','mean','holm']].round(5).to_string(index=False))
