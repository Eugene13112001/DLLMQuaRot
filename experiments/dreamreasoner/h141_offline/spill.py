"""Propagation from two sites to the remainder of the block. Tests resample tasks, not branches."""
from common import *
rng=np.random.default_rng(14102)
t=pd.read_csv('forks.csv.gz')
t['first_flip']=t['first']>0
t['single']=t['first']==1
t['double']=t['first']==2
t['persisted_site']=t.overlap.gt(0)
t['new_peers']=t.third_n>t.overlap
t['answer']=t.delta.abs()
t['earlier_only']=t.first_flip&~t.pair.astype(bool)
t['changed_either']=t.pair
t['both_changed']=t.pair_change.eq(2)
t['delay_preferred_delta']=t.delta.where(t.ref=='B',-t.delta)
t['nonsync']=t.a_wait.ne(t.b_wait)
t['both1']=t.a_wait.eq(1)&t.b_wait.eq(1)
t['competing']=np.select([t['first']==2,t['first']==1,t.shock==1],['two','one','peers_only'],'none')
t['raw']=True;t['unique']=t['pick'].eq(1)
t['leader']=t.unique & (t.ref=='B')
t['strict']=t.leader & t.exact.eq(1)
t['isolated']=t.strict & t.extra.eq(0)
t['no_later']=t.leader & t.extra.eq(0)
t['rank2']=t.leader & (t['rank']==2)
t['graded']=t.main.eq(1)&(t.ref=='B')
fields=['first_flip','single','double','a_changed','b_changed','pair','both_changed','third','local','shock','third_n','persisted_site','new_peers','extra','answer','delta']
groups=[];paths=[];units=[];tests=[]
def stats(v,code,metric,x):
 s=v.assign(flag=np.asarray(x,int)).groupby(['uid','flag'])[metric].mean().unstack().reindex(columns=[0,1]).dropna()
 if not len(s):return
 s.columns=['low','high'];s['diff']=s.high-s.low
 units.append(s.reset_index().assign(cohort=cohort,mode=m,kind=kind,contrast=code,metric=metric))
 tests.append(dict(cohort=cohort,mode=m,kind=kind,contrast=code,metric=metric,low=s.low.mean(),high=s.high.mean(),
            family=cohort+('_kinds' if kind=='both' else '_propagation'),**mean_test(s['diff'],rng)))
for cohort in ['raw','unique','leader','strict','isolated','no_later','rank2','graded']:
 a=t[t[cohort]]
 for (m,kind),v in a.groupby(['mode','kind']):
  rec=dict(cohort=cohort,mode=m,kind=kind,tasks=v.uid.nunique(),rows=len(v),states=v.state.nunique(),graded=v.delta.count(),wins=(v.delta==1).sum(),losses=(v.delta==-1).sum())
  groups.append({**rec,**v[fields].mean().to_dict(),**v.route.value_counts().to_dict()})
  for by in ['competing','route','type','same','shock','pair','extra','both1']:
   for level,b in v.groupby(by):
    paths.append(dict(cohort=cohort,mode=m,kind=kind,by=by,level=level,rows=len(b),tasks=b.uid.nunique(),graded=b.delta.count(),wins=(b.delta==1).sum(),losses=(b.delta==-1).sum(),**b[fields].mean().to_dict()))
  if cohort=='raw' or kind=='unknown':continue
  for x,y in [('same','local'),('adj','local'),('first_flip','local'),('first_flip','third'),('pair','third'),('shock','third'),('shock','pair'),('shock','local'),('third','answer'),('third','delta'),('local','delta')]:
   b=v[v.n_rest>0] if x=='shock' or y=='third' else v
   stats(b,x,y,b[x])
  b=v[~v.first_flip & (v.n_rest>0)]
  stats(b,'shock_no_pair_flip','third',b.shock)
  b=v[(v.pair==0)&(v.n_rest>0)]
  stats(b,'shock_pair_same_final','third',b.shock)
  b=v[(v.shock==0)&(v.n_rest>0)]
  stats(b,'first_flip_no_shock','third',b.first_flip)
 if cohort=='raw':continue
 kind='both'
 for m,v in a[a.kind.isin(['Pure','Mixed'])].groupby('mode'):
  for y in ['local','pair','third','first_flip','shock','answer','delta']:
   stats(v,'Mixed-Pure',y,v.kind=='Mixed')
save(pd.DataFrame(groups).fillna({k:0 for k in ['both','third_only','pair_only','same_block']}),'fork_summary.csv')
save(paths,'fork_paths.csv');save(pd.concat(units),'fork_tasks.csv.gz')
res=holm(pd.DataFrame(tests));save(res,'fork_tests.csv')
print(res.query("cohort=='leader' and ((contrast=='Mixed-Pure' and metric=='local') or (kind=='Pure' and metric=='third'))").round(4).to_string(index=False))
c=pd.read_csv('forced.csv');rows=[]
for mode,b in [('both',c),*list(c.groupby('mode'))]:
 for endpoint,actual,control in [('other_position',(b.AB>0).astype(int),(b.EC>0).astype(int)),('answer',(b.correct_A-b.correct_B).abs(),(b.correct_E-b.correct_C).abs())]:
  dif=(actual-control).groupby(b.uid).mean()
  rows.append(dict(mode=mode,endpoint=endpoint,family='forced',n=len(b),free=actual.sum(),held=control.sum(),only_free=((actual==1)&(control==0)).sum(),only_held=((actual==0)&(control==1)).sum(),**mean_test(dif,rng)))
r=holm(pd.DataFrame(rows));save(r,'forced_tests.csv');print(r.to_string(index=False))
