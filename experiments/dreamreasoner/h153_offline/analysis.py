from extract import *

import scipy,platform

e=pd.read_csv('directions.csv.gz')
s=pd.read_csv('steps.csv.gz')
c=pd.read_csv('controls.csv')
x=e[e.pick & e.conflict].copy()
assert not e.duplicated(['id','side']).any() and len(x)==3244
def sets(g):
 yield 'all',g
 for by in [['kind'],['mode'],['mode','kind']]:
  for key,u in g.groupby(by):yield '_'.join(key),u
def count(g,control=False):
 out=dict(n=len(g),tasks=g.uid.nunique(),states=g.state.nunique(),changed=g.changed.sum(),early=g.early.sum(),
          first_is_final=((g.changed==1)&(g.new==g.at1)).sum(),old_after_one=(g.at1==g.old).sum(),
          held_final=((g.wait>1)&(g.new==g.at1)&g.changed.eq(1)).sum(),
          moved=g.moved.sum(),has_new=g.new_content.sum(),near_flip=g.first_near.sum(),first_new=g.first_new.sum(),at_write_up=(g.pw>g.p0).sum(),
          right_first=g.right_context.sum(),wait_median=g.wait.median(),context_median=g.context_n.median(),
          p0=g.p0.median(),p1=g.p1.median(),pw=g.pw.median())
 if control:
  out.update(preserved_correct=g.forced_ok.sum(),natural_correct=g.natural_ok.sum(),loss=(g.effect<0).sum(),gain=(g.effect>0).sum(),
             no_spill=(g.others==0).sum(),cap_loss=((g.effect<0)&(g.n_reason=='cap_no_answer')).sum(),
             loop_loss=((g.effect<0)&(g.n_repeat>0)).sum(),net=g.effect.sum())
 else:
  out.update(graded=g.delayed_minus_now.count(),now_correct=((g.now_grade==1)&g.delay_grade.notna()).sum(),loss=(g.delayed_minus_now<0).sum(),
             gain=(g.delayed_minus_now>0).sum(),net=g.delayed_minus_now.sum())
 return out
def tables(groups,control,name):
 rows=[]
 for scope,t in groups.items():
  for group,g in sets(t):
   for cut in ['all','phase','bf_motion']+(['group'] if control else []):
    for k,j in ([('all',g)] if cut=='all' else g.groupby(cut)):
     rows.append(dict(scope=scope,sample=group,cut=cut,value=k,**count(j,control)))
 write(rows,name)
tables(dict(raw=e,unique=e[e.pick],main=x,strict=x[x.strict],single=x[x.no_follow]),False,'branches.csv')
tables(dict(all=c,changed=c[c.changed==1],original_wins=c[c.forced_ok==1],losses=c[c.effect==-1],
            competing=c[(c.changed==1)&(c.forced_ok==1)],strict_conflict=c[c.strict&c.conflict]),True,'controlled.csv')
# Per-side same order, identical grade denominator at the baseline.
r=c[(c.forced_ok==1)&(c.changed==1)].copy()
r['loss']=1-r.natural_ok
flags=dict(later=r.wait>1,first_late=r.early==0,unstable_after_one=r.at1!=r.new,
           old_elsewhere=r.moved>0,neighbor=r.first_near==1,right_first=r.right_context>0,new_visible=r.new_content==1)
out=[];rng=np.random.default_rng(153001)
def diff(g,flag,col):
 u=g.assign(flag=flag.loc[g.index].astype(int))
 agg=u.groupby(['uid','flag'])[col].agg(['sum','size']).unstack(fill_value=0)
 def parts(q):
  a=u[u.flag==q];return len(a),int(a[col].sum()),a.uid.nunique()
 n1,l1,t1=parts(1);n0,l0,t0=parts(0)
 row=dict(exposed=n1,events1=l1,tasks1=t1,unexposed=n0,events0=l0,tasks0=t0)
 if not n1*n0:return row
 d=l1/n1-l0/n0
 row.update(diff=d)
 if min(t1,t0)<4:return row
 ar=agg.loc[:,[('sum',1),('size',1),('sum',0),('size',0)]].to_numpy(float)
 res=[]
 for _ in range(20):
  a,b,h,k=ar[rng.integers(len(ar),size=(1000,len(ar)))].sum(1).T
  good=(b>0)&(k>0)
  res.extend(a[good]/b[good]-h[good]/k[good])
 lo,hi=np.quantile(res,[.025,.975])
 row.update(lo=lo,hi=hi,p=(1+np.sum(abs(np.array(res)-d)>=abs(d)-1e-12))/(len(res)+1))
 return row
for k,g in sets(r):
 for label,flag in flags.items():
  out.append(dict(family='direct' if k=='all' else 'direct_groups',sample=k,test=label,**diff(g,flag,'loss')))
# On broad branches, both outcomes at the same fork may contain other later edits.
# Use only one side at a time when checking the sign of a switch.
for label,g in [('main',x),('strict',x[x.strict])]:
 for k,v in sets(g):
  for side,h in v.groupby('side'):
   j=h[(h.now_grade==1)&h.delay_grade.notna()].copy()
   j['loss']=1-j.delay_grade
   if len(j):out.append(dict(family='order',sample=label+'_'+k+'_'+side,test='changed',**diff(j,j.changed,'loss')))
# Onset analysis. Each candidate compared against itself on immediately preceding step.
risk=s.merge(x[['id','side','uid','mode','kind','strict','first','changed','wait']],on=['id','side'],validate='m:1')
risk=risk[(risk['first']==0)|(risk.lag<=risk['first'])].copy()
prev=risk[['id','side','lag','near','takes_old','new_content','count']].copy()
prev.lag+=1
same=risk[(risk.lag==risk['first'])&(risk.lag>=2)].merge(prev,on=['id','side','lag'],suffixes=['','_before'],validate='1:1')
write(same,'onset_pairs.csv')
def exact(g,v):
 from collections import Counter
 a=pd.Series(v.to_numpy(),index=g.uid).groupby(level=0).sum().to_numpy(int)
 ct=Counter({0:1})
 for i in a[a!=0]:
  w=Counter()
  for k,n in ct.items():w[k+i]+=n;w[k-i]+=n
  ct=w
 if sum(a!=0)<4:return np.nan
 return sum(n for k,n in ct.items() if abs(k)>=abs(a.sum()))/sum(ct.values())
for scope,j in [('main',same),('strict',same[same.strict])]:
 for k,g in sets(j):
  for feature in ['near','takes_old','new_content']:
   d=g[feature]-g[feature+'_before']
   out.append(dict(family='onset',sample=scope+'_'+k,test=feature,exposed=len(g),unexposed=len(g),tasks1=g.uid.nunique(),events1=g[feature].sum(),
                    events0=g[feature+'_before'].sum(),diff=d.mean(),p=exact(g,d)))
tests=pd.DataFrame(out)
for family,h in tests.groupby('family'):
 p=h.p.fillna(1).sort_values()
 tests.loc[p.index,'holm']=np.minimum(1,np.maximum.accumulate(p.values*np.arange(len(h),0,-1)))
tests.loc[tests.p.isna(),'holm']=np.nan
write(tests,'tests.csv')

# Across directions, compare the stage where the final predicted replacement was already present.
statuses=[]
for key,u in sets(c):
 for name,v in [('all',u),('lost',u[u.effect==-1]),('won',u[u.effect==1]),('kept_changed',u[(u.group=='kept')&(u.changed==1)])]:
  statuses.append(dict(sample=key,outcome=name,**count(v,True)))
write(statuses,'conditions.csv')
# Count immediate loss of the original prediction after writing the opposite candidate.
# At later steps, only positions still at risk of the very first change are included.
rows=[]
for k,g in sets(risk):
 for label,j in [('first',g[g.lag==1]),('later',g[g.lag>=2])]:
  for key,h in j.groupby(['near','takes_old']):
   rows.append(dict(sample=k,stage=label,neighbor=key[0],same_token=key[1],steps=len(h),tasks=h.uid.nunique(),
                    first_changes=h.change.sum(),persistent=(h.change*h.changed).sum()))
write(rows,'at_risk.csv')
Path('environment.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),indent=2))
print(tests.query("sample in ['all','main_all','strict_all','main_Pure','main_Mixed']").round(4).to_string(index=False))
print(pd.DataFrame(statuses).query("outcome=='lost'").iloc[:,:13].to_string(index=False))
