from common import *
import re
d=pd.read_csv('cases.csv',dtype=str,keep_default_na=False)
rows=[]
for r in d.itertuples():
 x,op,y,start=re.fullmatch(r'([\d·]+)\s*([*×+−\-]|\\times|\\cdot)\s*([\d·]+)\s*=\s*(.*)',r.pattern[:-1]).groups()
 start=start.replace('−','-')
 options=[];uncond=[]
 for digit in '0123456789':
  a=x.replace('·',digit);b=y.replace('·',digit)
  if digit!=r.operand and ((len(a)>1 and a[0]=='0') or (len(b)>1 and b[0]=='0')):continue
  z=str(int(a)+int(b) if op=='+' else int(a)-int(b) if op in '-−' else int(a)*int(b))
  ch=z[len(start):len(start)+1] or '_'
  uncond.append(ch)
  if z.startswith(start) and ch.isdigit():options.append((digit,ch))
 assert (r.operand,r.truth) in options
 out=[c for _,c in options]
 rows.append(dict(key=r.key,n=r.n,uid=r.uid,mode=r.mode,first=r.first,end=r.end,pattern=r.pattern,prior=r.prior,post=r.post,actual=r.operand_end,
  alternatives=' '.join(k+'→'+v for k,v in options),possible=len(out),raw_variants=len(set(uncond)),variants=len(set(out)),supported=r.prior in out,post_supported=r.post in out,
  delta=int(r.delta),proposed_correct=int(r.prior==r.truth)))
s=pd.DataFrame(rows)
save(s,'dependence.csv')
g=s.assign(vary=s.variants>1).groupby(['first','end','vary','supported'])
save(g.agg(n=('uid','size'),tasks=('uid','nunique'),pre=('proposed_correct','sum'),improved=('delta',lambda x:sum(x==1)),lost=('delta',lambda x:sum(x==-1))).reset_index(),'dependence_counts.csv')
print(s[s['first']=='left'].groupby([s.variants>1,s.supported]).delta.value_counts())
print(s[s.pattern.isin(['2944+431·=72·','2944+431·=725·','131*23·=30·','137*22·=30·','19*174·=332·'])].drop_duplicates('pattern')[['pattern','alternatives','prior','post']].to_string(index=False))
