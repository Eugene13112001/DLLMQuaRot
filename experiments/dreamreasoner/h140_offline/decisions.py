"""Frozen first-edit and first-check routing. Use the entire recorded H17 policy or native, never invent a continuation."""
from local import *
from scipy.stats import binomtest,fisher_exact
a=load()
a=a[(a.src=='H82') & a.clean.eq(True) & a.prefix].copy()
s=pd.read_csv('timeline.csv.gz',usecols=['key','n','category','value35','order35'])
a=a.merge(s,on=['key','n'],validate='1:1')
a['route']=np.select([a.h_new==a.block+a.bfpos,a.bfpos==a.qa],['restore','depart'],'third')
a['delta']=a.h17-a.native
a['exact_step']=a.edit & a.H82swap.eq(1)&a.route.eq('restore')
a['which']=a.category.mask(a.category.eq('Pure')&a.strict.eq(1),'strict_Pure')
a['score']=a.both_base35+a.both_dir35-a.gap
a['sign']=a.both_dir35>0
a['pos']=a.score>0
a['alone']=a.both_base35>a.gap
a['both']=a['sign']&a.pos
a['oracle_order']=a.qa!=a.bfpos
a['oracle_pure']=a.kind=='Pure'
a['oracle_strict']=a.which=='strict_Pure'
a['oracle_mixed']=a.kind=='Mixed'
a['oracle_action']=a.route.eq('restore')&a.oracle_order
cols=['uid','key','mode','category','which','strict','route','n','block','step','native','h17','result','delta','gap','score','both_dir35','value35','order35','edit','ordinal','h_new','qa','qb','bfpos','H82swap','exact_step','strict_grade']
save(a[a.edit | a.ordinal.eq(0)][cols],'h17_landmarks.csv')
counts=[];tests=[];routed=[]
for scope,u in [('first',a[a.ordinal==0]),('edit',a[a.edit])]:
 for m,g in u.groupby('mode'):
  assert g.uid.is_unique
  for feature in (['category','which','route','exact_step'] if scope=='edit' else ['category','which']):
   for value,b in g.groupby(feature):
    cnt=b.result.value_counts()
    counts.append(dict(scope=scope,mode=m,feature=feature,level=value,n=len(b),fixed=cnt.get('fixed',0),spoiled=cnt.get('spoiled',0),
             right=cnt.get('right',0),wrong=cnt.get('wrong',0),mean=b.delta.mean(),fix_rate=b[b.native==0].h17.mean(),harm_rate=1-b[b.native==1].h17.mean()))
  for policy in ['sign','pos','alone','both','oracle_order','oracle_pure','oracle_mixed','oracle_strict']+(['oracle_action'] if scope=='edit' else []):
   r=g[policy]
   yes=g[r];no=g[~r]
   # no first-step intervention estimated, use complete archived trajectories
   y=np.where(r,g.h17,g.native)
   rec=dict(family=scope,mode=m,policy=policy,n=len(g),take=len(yes),fixed_kept=(yes.delta==1).sum(),spoiled_kept=(yes.delta==-1).sum(),
            missed_fixes=(no.delta==1).sum(),avoided_losses=(no.delta==-1).sum(),correct=y.sum(),native=g.native.sum(),h17=g.h17.sum(),
            net_vs_h17=(y-g.h17).sum(),net_vs_native=(y-g.native).sum())
   nf,ns=rec['missed_fixes'],rec['avoided_losses']
   rec['p']=binomtest(ns,nf+ns).pvalue if nf+ns else 1.
   tests.append(rec)
   for uid,bit,j in zip(g.uid,r,y):routed.append(dict(scope=scope,mode=m,uid=uid,policy=policy,take=int(bit),correct=j))
save(counts,'h17_split.csv')
t=holm(pd.DataFrame(tests));save(t,'routes.csv');save(routed,'routes_by_task.csv.gz')
print(t[t.family=='edit'][['mode','policy','n','take','fixed_kept','spoiled_kept','missed_fixes','avoided_losses','net_vs_h17','holm']].to_string(index=False))
