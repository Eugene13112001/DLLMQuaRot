from stats import *
def read(k):return get(k+'.csv.gz')
cat=get('catalog.csv')
d=read('branches')
main=d[d.pick&d.conflict&d.same_prefix.eq(1)&d.preloop.eq(0)].copy()
c=get('controlled.csv')
def strata(q):
 yield 'all',q
 for n,g in q.groupby('kind'):yield n,g
 for n,g in q.groupby('mode'):
  yield n,g
  for k,s in g.groupby('kind'):yield n+'_'+k,s
def criteria(g):
 for n in [1,4,8,16]:
  yield 'return'+str(n),[(g[k+'_change']==1)&(g[k+'_span']>=n)&(g[k+'_old_span']<n) for k in 'AB']
 for n in [4,8]:
  yield 'any'+str(n),[(g[k+'_change']==1)&(g[k+'_span']>=n) for k in 'AB']
 yield 'word4',[(g[k+'_change']==1)&(g[k+'_span']>=4)&(g[k+'_old_span']<4)&(g[k+'_word']==1) for k in 'AB']
 yield 'break4',[(g[k+'_change']==1)&(g[k+'_span']<4)&(g[k+'_old_span']>=4) for k in 'AB']
 yield 'copy128',[(g[k+'_copy']>=12)&g.clear128.eq(1) for k in 'AB']
 yield 'run128',[(g[k+'_run']>=9)&g.clear128.eq(1) for k in 'AB']
 yield 'copy_high',[(g[k+'_copy']>=60)&g.clear128.eq(1) for k in 'AB']
 yield 'self_repeat',[(g[k+'_self_repeat']>0)&g.clear128.eq(1) for k in 'AB']
def analysis():
 metrics=[];results=[];detail=[]
 for cohort,g in [('primary',main),('strict',main[main.strict]),('isolated',main[main.no_follow]),('complete',main[main.both_end==1]),('all_unique',d[d.pick&(d.same_prefix==1)&(d.preloop==0)]),('raw',d[(d.same_prefix==1)&(d.preloop==0)]),('controlled',c)]:
  for rule,(a,b) in criteria(g):
   exp=(b.astype(int)-a.astype(int))
   q=g[exp!=0].copy()
   q['returns']=np.where(a[exp!=0],'A','B')
   q['gain']=exp*q.delta;q['loop_gain']=exp*q.loop_delta;q['cap_gain']=exp*q.cap_delta
   q['rule']=rule;q['cohort']=cohort
   if cohort in ['primary','controlled']:detail.append(q)
   for section,s in strata(q):
    key=dict(cohort=cohort,rule=rule,group=section)
    rated=s[s.gain.notna()]
    w=(s.returns=='A')
    both=s.A_loop*s.B_loop
    metrics.append(dict(**key,n=len(s),tasks=s.uid.nunique(),evaluated=len(rated),gain=(s.gain==1).sum(),loss=(s.gain==-1).sum(),pass2=(s.outcome=='both_ok').sum(),fail2=(s.outcome=='both_bad').sum(),loop_only=(s.loop_gain==1).sum(),loop_other=(s.loop_gain==-1).sum(),loop_both=both.sum(),cap_only=(s.cap_gain==1).sum(),cap_other=(s.cap_gain==-1).sum(),a=w.sum(),b=(~w).sum()))
    for label in ['gain','loop_gain','cap_gain']:
     if not s[label].notna().any():continue
     test=sign(s.uid,s[label]);results.append(dict(**key,label=label,**test))
 save(metrics,'summary.csv');save(adjust(pd.DataFrame(results),['cohort','label']),'tests.csv')
 save(pd.concat(detail),'comparisons.csv.gz')
 q=main.copy()
 side=[]
 for k in 'AB':
  j='B' if k=='A' else 'A'
  f=q[['id','uid','mode','kind','strict','no_follow','bl','outcome']].copy()
  for field in ['change','old','new','span','ref','old_span','word','cap','loop','period','start','copy','run','self_repeat','pos','size','sha']:f[field]=q[k+'_'+field]
  f['arm']=k;f['grade']=q['grade'+k];f['other']=q['grade'+j]
  f['return4']=(f.change==1)&(f.span>=4)&(f.old_span<4)
  f['delay']=f.start-f.bl
  f['other_loop']=q[j+'_loop']
  side.append(f)
 v=pd.concat(side);save(v,'directions.csv.gz')
 print(get('summary.csv').query('cohort=="primary" and group=="all"').to_string(index=False),flush=True)
def trajectory():
 agg=[];records=[];tests=[]
 for source in ['events','hidden']:
  v=read(source).merge(cat[['sha','mode','uid','length','period','onset','grade','complete','cap']],on='sha',validate='m:1')
  v=v[v.span.notna()].copy()
  v['terminal']=(v.period>0).astype(int);v['return4']=(v.span>=4)&(v.old_span<4)
  v['return8']=(v.span>=8)&(v.old_span<8)
  v['return1']=(v.span>=1)&(v.old_span<1)
  if source=='hidden':
   v['top']=v.ref35==v.new;v['high']=v['top']&(v.near35>.95)
  v['phase']=np.select([v.terminal.eq(0),v.onset<=v.bl,v.onset<v.bl+32,v.onset<v.bl+256],['no_loop','already','same_block','next_256'],default='later')
  v['conf']=v.prob if source=='hidden' else v.p
  channels=['return1','return4','return8']+(['top','high'] if source=='hidden' else [])
  for group,b in strata(v):
   for name,h in [('all',b),*b.groupby('phase')]:
    w=h[h.change==1]
    agg.append(dict(source=source,group=group,phase=name,n=len(h),traces=h.sha.nunique(),tasks=h.uid.nunique(),changed=len(w),**{k:int(w[k].sum()) for k in channels}))
  pre=v[(v.change==1)&(v.bl>=32)&(v.bl+32<=v.onset)]
  for group,h in strata(pre):
   h=h.sort_values(['sha','n']).drop_duplicates('sha').copy()
   h['group']=group;h['source']=source
   records.append(h)
   for label in channels:
    for target in ['grade','terminal']:
     w=h.dropna(subset=[target])
     a=w[label].astype(bool);y=w[target];l=y[a];r=y[~a]
     if not min(len(l),len(r)):continue
     diff=l.mean()-r.mean();ids,tasks=pd.factorize(w.uid)
     infl=np.where(a,(y-l.mean())/len(l),-(y-r.mean())/len(r))
     e=contrast(ids,diff,infl) if min(l.sum(),r.sum(),(1-l).sum(),(1-r).sum(),w.uid[a].nunique())>=5 else dict(delta=diff)
     tests.append(dict(source=source,group=group,flag=label,target=target,n1=len(l),n0=len(r),yes1=l.sum(),yes0=r.sum(),tasks=len(tasks),**e))
 save(pd.concat(records),'first.csv.gz');save(agg,'coverage.csv');save(adjust(pd.DataFrame(tests),['target','source']),'first_tests.csv')
if __name__=='__main__':analysis();trajectory()
