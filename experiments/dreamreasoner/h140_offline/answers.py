"""Task-level H17 labels. Matched initial signatures, plus descriptive whole-trajectory controls."""
from local import *
from scipy.stats import mannwhitneyu
rng=np.random.default_rng(14003)
a=load();a=a[a.src=='H82'].copy()
assert not a.loc[a.edit,'key'].duplicated().any()
a['first']=a.prefix & a.ordinal.eq(0)
a['any_path']=True
a['first_conflict']=a.prefix & (a.kind!='Same') & ~a[a.prefix & (a.kind!='Same')].key.duplicated().reindex(a.index,fill_value=True)
a['same_act']=a.edit & (a.h_new==a.block+a.bfpos)
a['same_act2']=a.same_act&(a.bfpos==a.qb)
print(a.groupby(['mode','result'],dropna=False)[['first','first_conflict','edit','same_act','same_act2']].sum())
cols=[]
for l in L:
 a[f'score{l}']=a[f'both_base{l}']+a[f'both_dir{l}']-a.gap
 a[f'base{l}']=a[f'both_base{l}']-a.gap
 cols.extend([f'both_dir{l}',f'score{l}',f'base{l}',f'norm{l}'])
metrics=['both_dir','score','base','norm']
cohorts=[]
for scope in ['first','first_conflict','edit','same_act','same_act2','prefix','any_path']:
 for cat in ['all','Same','Pure','Mixed']:
  d=a[a[scope] & (True if cat=='all' else a.kind==cat)]
  if d.empty:continue
  t=d.groupby(['uid','mode','key'],as_index=False).agg({**{x:'mean' for x in cols+['gap','err','block']},'n':'size',
             **{x:'first' for x in ['result','native','h17','clean','strict_grade','bench','domain']}})
  t['scope']=scope;t['kind']=cat;cohorts.append(t)
units=pd.concat(cohorts,ignore_index=True)
save(units,'h17_tasks.csv.gz')
save(units.groupby(['scope','kind','mode','clean','result'],dropna=False).size().reset_index(name='n'),'h17_coverage.csv')
def auc_summary(x,y,boot):
 x=np.asarray(x);y=np.asarray(y)
 m=len(x);n=len(y)
 if not m or not n:return {}
 d=x[:,None]-y[None,:]
 z=(d>0)+.5*(d==0)
 rec=dict(auc=z.mean(),positive_mean=x.mean(),negative_mean=y.mean())
 if min(m,n)<3:return rec
 rec['p']=mannwhitneyu(x,y,method='asymptotic',alternative='two-sided').pvalue
 if boot:
  # Resample independent tasks separately within each outcome.
  left=rng.multinomial(m,np.ones(m)/m,size=4000)/m
  right=rng.multinomial(n,np.ones(n)/n,size=4000)/n
  rec['lo'],rec['hi']=np.quantile(((left@z)*right).sum(1),[.025,.975])
 return rec
tests=[];opposite=[]
b=units[units.clean.eq(True)].copy()
assert (b.h17-b.native==b.result.map({'right':0,'wrong':0,'fixed':1,'spoiled':-1})).all()
for (scope,kind),d in b.groupby(['scope','kind']):
 # Two quantizers, same problem, opposite change in correctness
 for metric in ['both_dir','score','norm']:
  f=d[d.result=='fixed'].set_index('uid')
  s=d[d.result=='spoiled'].set_index('uid')
  ix=f.index.intersection(s.index).unique()
  for l in L:
   name=metric+str(l)
   if not len(ix):continue
   v=f.loc[ix,name]-s.loc[ix,name]
   opposite.append(dict(family=scope+'_'+metric,scope=scope,kind=kind,metric=metric,layer=l,**mean_test(v,rng)))
 for mode,c in d.groupby('mode'):
  assert c.uid.is_unique
  for endpoint,yes,no in [('direction','fixed','spoiled'),('fix','fixed','wrong'),('harm','spoiled','right')]:
   for grade in (['clean','strict'] if scope in ['first','edit','any_path'] else ['clean']):
    u=c if grade=='clean' else c[c.strict_grade.eq(True)]
    x=u[u.result==yes];y=u[u.result==no]
    if not len(x) or not len(y):continue
    for metric in metrics:
     for l in L:
      name=metric+str(l)
      test=auc_summary(x[name],y[name],metric in ['both_dir','score'] and grade=='clean' and scope in ['first','edit','any_path','first_conflict','same_act'])
      tests.append(dict(family='_'.join([scope,endpoint,grade,metric,'split' if kind in ['Pure','Mixed'] else kind]),
        scope=scope,kind=kind,mode=mode,endpoint=endpoint,grade=grade,metric=metric,layer=l,positive=yes,negative=no,n_pos=len(x),n_neg=len(y),**test))
t=holm(pd.DataFrame(tests));save(t,'h17_tests.csv')
o=holm(pd.DataFrame(opposite));save(o,'h17_opposite.csv')
print(t.query("scope in ['first','edit','any_path'] and metric=='both_dir' and kind=='all' and grade=='clean' and endpoint=='direction'")[['scope','mode','layer','n_pos','n_neg','auc','lo','hi','holm']].round(4).to_string(index=False))
print('Holm significant',len(t[t.holm<.05]))
