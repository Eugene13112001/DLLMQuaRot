from stats import *
from scipy.stats import fisher_exact
assert p.mismatch.sum()==0 and len(p)==176 and len(e)==723
z=n.merge(e[J+['retained','same','next_swap','defer','advance','qtext','rtext']],on=J,validate='many_to_one')
z['direct']=z.both_next*z.persist
z['near']=z.dist.eq(1)
z['far']=z.dist.ge(8)
z.query('direct==1').to_csv('direct.csv',index=False)
z.query('persist==1 and effect!=0').to_csv('outcome_examples.csv',index=False)
for sub in [z,z.query('event==1'),z.query('same==1 and retained==1')]:
 print('n',len(sub),'flip',sub.flip.sum(),'persist',sub.persist.sum(),'direct',sub.direct.sum(),'pairs with flip',len(sub.query('flip==1').drop_duplicates(K)))
 print(sub.groupby('range',observed=True)[['flip','persist','direct']].sum())
 for name in ['flip','persist']:
  x=sub[sub.near|sub.far].groupby(J+['near'])[name].mean().unstack().dropna()
  v=(x[True]-x[False]).groupby('id').mean()
  print(name,len(x),len(v),v.mean(),np.quantile(np.random.default_rng(42).choice(v,(10000,len(v))).mean(1),[.025,.975]))
print('retained',e.query('same==1 and retained==1')[['anyflip','anypersist']].agg(['size','sum']))
print('direct',z.query('direct==1').groupby('effect').size(),z.query('direct==1').drop_duplicates(K).groupby('effect').size())
print('first swap',e.query('event==1').groupby('effect')[['anyflip','anypersist','retained']].sum())
print('at first differing block',e.query('first_block_event==1 and df==1').groupby('effect')[['first_in_rem','anypersist','anyflip','retained']].sum())
print('all',N[['flip','persist']].sum(),E.groupby('sample')[['n','flips','persists','direct']].sum())
print('first by method',table(n[n.event==1],['method','range']))
print('both same',z.query('same==1 and retained==1 and persist==1 and effect!=0')[K+['event','qnext','rnext']].head(9))
print('first fisher',fisher_exact([[31,6],[107,32]]))
print('none',e.query('n==0').shape)
print('direct overall',z.groupby('method').direct.sum())
print('decision',z.query('direct==1 and next_swap>t+1').groupby('effect').size())
