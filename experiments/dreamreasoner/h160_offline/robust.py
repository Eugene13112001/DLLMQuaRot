from stats import *
from analysis import read,cat,strata,main
from scipy.stats import binomtest
p=read('precursor').merge(cat[['sha','archive','digest','complete']],on='sha')
p['domain']=np.where(p.uid.str.contains('code|lcb'),'code','math')
p['depth']=p.bl//1024
p['repeat']=(p.duplicates>0).astype(int)
out=[]
for source,v in p.groupby('source'):
 for cohort,u in [('all',v),('complete',v[v.complete==1]),('block',v.sort_values('n').drop_duplicates(['sha','bl'])),('output',v.drop_duplicates(['digest','bl','pos','kind'])),('native',v[v.archive=='native']),('edits',v[v.archive=='edits'])]:
  for group,b in [('all',u),*u.groupby('kind'),*u.groupby('mode')]:
   for exp,s in [('repeat',b[b.returned==1]),('returned',b)]:
    if len(s)<10:continue
    for control,tags in [('length',['mode','domain','depth','kind','archive']),('task',['sha'])]:
     cols=tags+(['repeat'] if exp=='returned' else [])
     y=s.soon;x=s[exp]
     lev=s.groupby(cols)[exp].transform('mean')
     mask=lev.between(0,1,inclusive='neither')
     if not mask.sum():continue
     z=x-lev;r=y-s.groupby(cols).soon.transform('mean')
     beta=z@r/(z@z)
     infl=z*(r-z*beta)/(z@z)
     ids,uid=pd.factorize(s.uid)
     n=[s.uid[mask&(y==1)&(x==l)].nunique() for l in [0,1]]
     result=contrast(ids,beta,infl) if min(n)>=5 else dict(delta=beta)
     out.append(dict(source=source,cohort=cohort,group=group,exposure=exp,control=control,n=mask.sum(),tasks=s.uid[mask].nunique(),positive0=n[0],positive1=n[1],**result))
r=adjust(pd.DataFrame(out),['source','cohort'])
save(r,'adjusted.csv')
print(r.query('source=="events" and cohort=="all" and group=="all"').round(6).to_string(index=False))
print(r.query('source=="events" and cohort=="all" and exposure=="repeat" and control=="length"').round(6).to_string(index=False))
# Does the apparent direction change if both branches actually stay under budget?
t=read('comparisons').query('cohort=="primary" and rule=="return4"')
o=[]
for k,v in [('all',t),('under',t[(t.A_cap+t.B_cap)==0]),('no_loop',t[(t.A_loop+t.B_loop)==0]),('unique_out',t.assign(sig=t.apply(lambda r:tuple(sorted((cat.digest[cat.sha==r.A_sha].iloc[0],cat.digest[cat.sha==r.B_sha].iloc[0]))),axis=1)).drop_duplicates('sig'))]:
 for group,s in strata(v):
  for field in ['gain','loop_gain']:
   if s[field].count()==0:continue
   w=s.dropna(subset=[field]);ix,ids=pd.factorize(w.uid)
   mat=np.bincount(ix,weights=w[field]);counts=np.bincount(ix)
   rng=np.random.default_rng(16001)
   jj=rng.integers(0,len(ids),size=(10000,len(ids)))
   boot=mat[jj].sum(1)/counts[jj].sum(1)
   low,high=np.quantile(boot,[.025,.975])
   o.append(dict(subset=k,group=group,label=field,delta=w[field].mean(),lo=low,hi=high,**sign(w.uid,w[field])))
save(adjust(pd.DataFrame(o),['label']),'sensitivity.csv')
print(get('sensitivity.csv').query('group=="all"').round(5).to_string(index=False))
