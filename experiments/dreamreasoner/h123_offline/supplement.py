from pathlib import Path
import pandas as pd,numpy as np,os
from scipy.stats import binomtest
os.chdir(Path(__file__).parent)
def read(k):return pd.read_csv('results/'+k,low_memory=False)
def save(t,name):t.to_csv('results/'+name+'.csv',index=False)
u=read('observed.csv.gz')
x=u.merge(read('path_audit.csv.gz')[['id','exact']],on='id',validate='1:1')
tests=[]
def one(scope,g,y='persist128',group='revision_B'):
 a=g.groupby(['uid',group])[y].mean().unstack().reindex(columns=[0,1])
 b=(a[1]-a[0]).dropna()
 pos=sum(b>1.e-10);neg=sum(b< -1.e-10)
 d=dict(scope=scope,outcome=y,feature=group,n=len(g),paired=len(b),positive=pos,negative=neg,effect=b.mean(),p_sign=binomtest(pos,pos+neg).pvalue if pos+neg else (1 if len(b) else np.nan))
 for i,z in g.groupby(group):
  d['n%d'%i]=z[y].count();d['mean%d'%i]=z[y].mean()
 tests.append(d)
for name,g in [('H104',x[x.source=='H104']),('H94',x[x.source=='H94']),('exact_history',x[x.primary&(x.source=='historical')&x.exact]),('no_new_edit',x[x.primary&(x.source=='historical')&(x.free>=128)])]:
 for scope,d in [('all',g),('BF',g[(g.ref=='B')&g.local_leader_A])]:
  for mode,a in [('all',d),*d.groupby('mode')]:
   for kind,z in [('all',a),*a.groupby('kind')]:
    one('_'.join([name,scope,mode,kind]),z)
    if z.delta.notna().any():one('_'.join([name,scope,mode,kind]),z,'delta')
    one('_'.join([name,scope,mode,kind]),z,'revision_B','within_high')
r=pd.DataFrame(tests)
p=r.p_sign.fillna(1).sort_values();r['holm']=(p*np.arange(len(p),0,-1)).cummax().clip(upper=1).where(r.p_sign.notna())
save(r,'robust_sign')
print(r[(r.scope.str.endswith('BF_all_all'))].round(4).to_string(index=False))
# H94 repair explicitly ties E and A to the prefix of B.
d=read('H94_repair.csv')
print(d.groupby('mode')[['min','max']].sum())
# Direct H104 planned additional arms, with the original predicted ID at the competing position.
h=read('H104_jobs.csv')
items=[]
for row in h.itertuples():
 for arm,field in [('C','B'),('E','A')]:
  if not getattr(row,'new_'+arm):continue
  items.append(dict(uid=row.uid,mode=row.mode,fid=row.fid,arm=arm,source=row.right if arm=='C' else row.left,step=row.rn if arm=='C' else row.ln,choose=getattr(row,field),defer=row.A if arm=='C' else row.B,forced_id=getattr(row,field+'_initial'),natural_id=getattr(row,field+'_natural'),kind=row.kind,strict_leaders=int(row.local_leader_A and row.ref=='B'),pre_hash=row.hash))
y=pd.DataFrame(items);assert len(y)==55 and y.strict_leaders.sum()==23 and (y.natural_id!=y.forced_id).all()
save(y,'H104_new_arms')
# Convert matched24 to an explicit work list including conditional work.
rows=[]
for x in read('replay_keys.csv').query('matched24').to_dict('records'):
 for arm in ['B','C','E']:
  if arm=='E' and not x['need_E']:continue
  rows.append({**x,'arm':arm,'condition':'only_if_B_revises_A' if arm=='C' else 'always','choose':x['A' if arm=='E' else 'B'],'defer':x['B' if arm=='E' else 'A'],'force_token':-1 if arm=='B' else x['force_'+arm+'_token']})
jobs=pd.DataFrame(rows)
assert not jobs.duplicated(['state','arm']).any() and len(jobs)==474 and jobs.condition.eq('always').sum()==282
save(jobs,'matched24_new_arms')
