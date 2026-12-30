"""Identical task support for both quantizers and both periods, plus sequence base rates."""
from local import *
rng=np.random.default_rng(14006)
a=pd.read_csv('native_task_bands.csv.gz')
assert not a.duplicated(['uid','mode','band']).any()
cols=['Pure','Mixed','token_only','order','value','strict_pure']
tests=[];units=[]
for scope,u in [('all',a),('complete',a[a.complete==1])]:
 wide=u.pivot(index='uid',columns=['mode','band'],values=cols)
 for band in ['1-4k','4-8k','8-16k','16k+']:
  for c in cols:
   t=wide[c].reindex(columns=pd.MultiIndex.from_product([['Q','K'],['0-1k',band]])).dropna()
   t.columns=['Q0','Q1','K0','K1']
   if len(t)==0:continue
   t['dq']=t.Q1-t.Q0;t['dk']=t.K1-t.K0;t['diff']=t.dq-t.dk
   for mode,s in [('QuMix','dq'),('dLLM','dk'),('Q-K','diff')]:
    tests.append(dict(family=scope+'_'+mode,scope=scope,mode=mode,period=band,metric=c,**t.mean().to_dict(),**mean_test(t[s],rng)))
   units.append(t.assign(scope=scope,period=band,metric=c).reset_index())
save(pd.concat(units),'paired_period_tasks.csv.gz')
t=holm(pd.DataFrame(tests));save(t,'paired_period_tests.csv')
print(t.query("scope=='all' and mode=='Q-K' and metric in ['Pure','Mixed','token_only']").round(5).to_string(index=False))
# Null order of first appearance, conditional on trace counts, not independent event frequencies.
e=pd.read_csv('../h117_offline/input/events.csv')
e=e[e.primary==1].sort_values(['tag','n'])
counts=e.groupby('tag').kind.value_counts().unstack(fill_value=0)
first=pd.read_csv('native_first.csv').set_index('key').join(counts)
first['expected_Pure_first']=first.Pure/(first.Pure+first.token_only+first.Mixed)
first['observed_Pure_first']=first.sequence.isin(['only_order','order_first']).astype(float)
first['excess']=first.observed_Pure_first-first.expected_Pure_first
save(first.reset_index(),'sequence_null.csv')
rows=[]
for mode,b in first[first.sequence.isin(['order_first','token_first','same_step'])].groupby('mode'):
 rows.append(dict(mode=mode,family='both_seen',observed=b.observed_Pure_first.mean(),expected=b.expected_Pure_first.mean(),**mean_test(b.excess,rng)))
t=holm(pd.DataFrame(rows));save(t,'sequence_tests.csv')
print(t.round(5).to_string(index=False))
