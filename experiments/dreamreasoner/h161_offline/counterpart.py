from collections import Counter
from core import *
import bisect
E=load('token_ends.jsonl.gz')
w=pd.read_csv('contrasts.csv.gz')
a=pd.read_csv('anchors.csv').set_index('num')
m=pd.read_csv('equations.csv.gz').merge(pd.read_csv('equation_decisions.csv').query("explicit")[['expr','stated','true']]).merge(v,on='digest').sort_values('start').drop_duplicates('num').set_index('num')
def token(i,x):return bisect.bisect_right(E[i],len(t[i][:x].encode()))
refs={120:'Let\'s test with regular tetrahedron',197:'no solution in (0, π/2)',82:'sum=9 odd => white',84:'5588 - 1692 = 3896',165:'From the first equation',130:'A&=(0,-16)'}
for j,phrase in refs.items():assert matches(j,phrase),(j,phrase)
def pair(i,j):
 s=a.loc[i]
 cue=t[i][s.char:s.stop]
 h=matches(j,cue)
 x=matches(j,refs[j])[0][0] if j in refs else h[0][0] if h else None
 method='review' if j in refs else 'literal' if h else 'none'
 # Navigation only. Require shared rare strings for an approximate reference.
 if x is None:
  left=compact(t[i][max(0,s.char-86):s.stop+86])
  text,ix=loc(j)
  hits=Counter()
  for p in range(0,len(left)-9,3):
   k=left[p:p+10]
   if len(set(k))<4 or text.count(k)>4:continue
   at=text.find(k)
   while at>=0:
    hits[round((at-p)/40)]+=1
    at=text.find(k,at+1)
  if hits and hits.most_common(1)[0][1]>=5:
   x=ix[min(len(ix)-1,max(0,hits.most_common(1)[0][0]*40+len(left)//2))]
   method='approx'
 r=dict(wrong=i,correct=j,match_type=method,matching_fragment=cue,correct_token=token(j,x) if x!=None else None,
  correct_context=snippet(j,x,305) if x!=None else '',literal_count=len(h))
 for side,n in [('wrong',i),('correct',j)]:
  if n in m.index:
   z=m.loc[n]
   r[side+'_arithmetic']=z.quote
   r[side+'_arithmetic_end']=token(n,z['at'])
 return r
table=pd.DataFrame([pair(int(i),int(j)) for i,j in w[['wrong','correct']].drop_duplicates().values])
save(table,'counterparts.csv')
print(table.match_type.value_counts(),len(table))
print(table[table.wrong_arithmetic_end.notna()].merge(a.reset_index(),left_on='wrong',right_on='num').query('wrong_arithmetic_end<pos')[['wrong','correct','wrong_arithmetic']].head())
