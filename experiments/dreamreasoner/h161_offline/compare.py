from core import *
a=pd.read_csv('screen.csv.gz')
s=a[a['primary']].copy()
assert s.groupby('digest').grade.nunique().max()==1
s=s.drop_duplicates('digest')
s['length']=s.digest.map({k:len(x) for k,x in T.items()})
s['eligible']=s.all_equalities>0
save(s,'screen_unique.csv')
out=[]
for k in ['all','Pure','Mixed']:
 for q in ['all','Q','K']:
  b=a[a['primary'] & ((a.kind==k)|(k=='all')) & ((a['mode']==q)|(q=='all'))]
  for filt in ['all','equations']:
   sub=b[b.all_equalities>0] if filt=='equations' else b
   g=sub.drop_duplicates('digest')
   pos=g[g.grade==1];neg=g[g.grade==0]
   # Contrast within the identical question, grouping distinct texts per outcome
   f=g.groupby(['uid','grade']).flag.mean().unstack().dropna()
   delta=(f[0]-f[1]) if len(f) else np.array([])
   npos=sum(delta>0);nneg=sum(delta<0);n=npos+nneg
   p=min(1.,2.*sum(math.comb(n,i) for i in range(min(npos,nneg)+1))/2**n)
   out.append(dict(kind=k,mode=q,subset=filt,negative=len(neg),neg_flags=neg.flag.sum(),positive=len(pos),pos_flags=pos.flag.sum(),tasks_both=len(f),higher_negative=npos,higher_positive=nneg,task_sign_p=p))
save(out,'screen_tasks.csv')
print(pd.DataFrame(out).head(6).to_string(index=False))
g=s[s.eligible].groupby('grade')[['length','all_equalities']].median()
print(g)
a=pd.read_csv('contrasts.csv.gz')
for x in [a,a[a['primary']]]:
 print(len(x),x.uid.nunique(),len(x.drop_duplicates(['wrong','correct'])),x.wrong.nunique(),x.correct.nunique())
print(a[a['primary']].groupby(['mode','kind','status']).size())
print(s.groupby('grade').flag.sum())
