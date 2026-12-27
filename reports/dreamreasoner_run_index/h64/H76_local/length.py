exec(open('run.py').read().split("rng=np.random")[0])
rng=np.random.default_rng(76002);rows=[];corr=[];by=[]
for m in 'QK':
 for scope in ['all','no_terminal']:
  mask=(M==m)&((scope=='all')|(term==0))
  for pol,(run,keep) in actions.items():
   for cat,part in [('all',swap),('Pure',pure==1),('Mixed',pure==0)]:
    score=y*keep*part
    for v in bands:
     sl=(S==v)&mask[tid];den=sl.sum()
     by.append(dict(mode=m,scope=scope,policy=pol,category=cat,position=v,n=len(set(tid[sl])),checks=den,net=score[sl].sum(),per100=100*score[sl].sum()/max(1,den) if den else ''))
    for cut in [4096,8192]:
     a=(P<cut);b=(P>=cut)&(P<cut*2)
     u,v=counts(a),counts(b)
     ix=mask&(L>=cut*2)&(u>0)&(v>0)
     early=100*counts(score*a)[ix]/u[ix];late=100*counts(score*b)[ix]/v[ix]
     diff=late-early
     if not len(diff):continue
     lo,hi=np.percentile(rng.choice(diff,(5000,len(diff))).mean(1),[2.5,97.5])
     rows.append(dict(mode=m,scope=scope,policy=pol,category=cat,cut=cut,n=len(diff),early=early.mean(),late=late.mean(),diff=diff.mean(),lo=lo,hi=hi))
    ix=mask&(col(T,'checks')>0)
    for metric,vals in [('net',counts(score)),('per100',100*counts(score)/col(T,'checks').clip(1)),('skipped',counts(~run))]:
     if cat!='all' and metric=='skipped':continue
     if np.ptp(vals[ix])==0:continue
     r,p=spearmanr(L[ix],vals[ix]);corr.append(dict(mode=m,scope=scope,policy=pol,category=cat,metric=metric,n=ix.sum(),rho=r,p=p))
save('paired_length',rows);save('length_correlations',corr);save('position',by)
for r in rows:
 if r['cut']==4096 and r['policy'] in ['H17','B'] and r['category']=='all':print(*[round(float(x),3) if isinstance(x,np.floating) else x for x in r.values()])
for r in corr:
 if r['policy']=='H17' and r['category']=='all':print(r)
print('totals',[(n,int(a.sum()),int((s*y).sum())) for n,(a,s) in actions.items()])
