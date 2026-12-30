from stats import *
p=get('predictions.csv.gz')
s=p[p.route.eq('quant')&p.label.eq('mutual')].copy()
s['band']=pd.cut(1-s.weak,[0,.3,.4,.5,1],labels=['low','mid1','mid2','high']).astype(str)
a=get('cases.csv.gz')
s=s.merge(a[['id','answer_diff','outcome','n_cap']],on='id',how='left',validate='1:1')
s['fix']=s.outcome.eq('fix');s['loss']=s.outcome.eq('loss')
s['scored_mutual']=s.answer_diff.notna()
assert s.scored_mutual.sum()==128
rows=[];tests=[]
for name,v in [('all',s),*s.groupby('kind'),*s.groupby('mode'),*s.groupby('domain'),('strict',s[s.strict]),('top2',s[s.top_two]),('direct',s[s.source!='aligned'])]:
 for k,x in v.groupby('band'):
  rows.append(dict(group=name,band=k,n=len(x),tasks=x.uid.nunique(),mutual=x.y.sum(),rate=x.y.mean(),scored=x.answer_diff.count(),diff=x.answer_diff.sum(),fix=x.fix.sum(),loss=x.loss.sum()))
 for target in ['y','answer_diff']:
  t=v.pivot_table(index=['uid','mode'],columns='band',values=target,aggfunc='mean')
  if 'low' not in t or 'high' not in t:continue
  t=t[['low','high']].dropna()
  if not len(t):continue
  diff=(t.low-t.high).groupby(level=0).mean()
  tests.append(dict(group=name,target=target,delta=diff.mean(),**sign(diff.index,np.sign(diff))))
save(rows,'bands.csv');save(adjust(pd.DataFrame(tests),['target']),'bands_test.csv')
print(pd.DataFrame(rows).query("group=='all'").to_string(index=False))
print(get('bands_test.csv').round(5).to_string(index=False))
# Does the apparent late signal survive excluding capped outcomes?
tests=[]
for sel,u in [('graded',a),('both_under',a[a.n_cap==0]),('strict',a[a.strict]),('math',a[a.domain=='Math'])]:
 for ctrl in ['same','pass','fail']:
  v=u[(u.answer_diff==1)|((u.answer_diff==0)&((ctrl=='same')|(u.outcome==ctrl)))]
  for f in ['length_ratio','jaccard_after','jac128','jac512']:
   t=v[v[f].notna()]; y=t.answer_diff.values.astype(bool);x=t[f].values
   r,h=auc(y,x)
   tests.append(dict(sample=sel,control=ctrl,feature=f,n1=y.sum(),n0=(~y).sum(),auc=r,mean1=x[y].mean(),mean0=x[~y].mean(),**contrast(pd.factorize(t.uid)[0],r-.5,h)))
save(adjust(pd.DataFrame(tests),['sample']),'late.csv')
print(get('late.csv').query("sample=='both_under' and control=='same'").round(4).to_string(index=False))
