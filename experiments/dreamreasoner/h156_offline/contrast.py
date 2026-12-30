from common import *
from scipy.stats import binomtest
s=get('states.csv')
c=get('consistency.csv')
assert s.row.equals(c.row)
r=pd.read_csv(src(155,'cases.csv'),dtype=str,keep_default_na=False)
assert r.key.equals(s.key)
t=s.join(c[['inconsistent','left_proposal','right_proposal','computed_right']])
t['post_if_left']=r.post.where(t['first']=='left','')
t['strict']=t.dependent.eq(1)&t.unsupported.eq(0)
t['used']=t.representative&t['first'].eq('left')
save(t[['row','job','mode','uid','pattern','left_proposal','right_proposal','computed_right','post_if_left','first','representative','strict','used','inconsistent','dependent','unsupported','flip_if_L','corrected_if_L']],'examples.csv')
out=[];pair=[];summary=[]
for name,sub in [('left',t[t.used]),('strict',t[t.used&t.strict])]:
 for mode,q in sub.groupby('mode'):
  for x,g in q.groupby('inconsistent'):
   out.append(dict(sample=name,mode=mode,inconsistent=x,n=len(g),tasks=g.uid.nunique(),flips=int(g.flip_if_L.sum()),fixed=(g.corrected_if_L==1).sum(),lost=(g.corrected_if_L==-1).sum()))
  scores=q.groupby(['uid','inconsistent']).flip_if_L.mean().unstack().dropna()
  diff=scores[1]-scores[0]
  for u,v in diff.items():pair.append(dict(sample=name,mode=mode,uid=u,consistent=scores.loc[u,0],inconsistent=scores.loc[u,1],delta=v))
  a,b=(diff>0).sum(),(diff<0).sum()
  summary.append(dict(sample=name,mode=mode,tasks=len(scores),higher=a,lower=b,tie=len(scores)-a-b,mean=diff.mean(),p_sign=binomtest(a,a+b).pvalue))
save(out,'local_summary.csv')
save(pair,'within_task.csv')
save(summary,'sign.csv')
print(pd.DataFrame(summary))
