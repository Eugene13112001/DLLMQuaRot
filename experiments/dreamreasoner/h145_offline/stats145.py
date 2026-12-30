from common import *
rng=np.random.default_rng(14501)
a=panel()
def est(d,y,x,base,extra):
 # Partial slope per one observed SD, cluster sandwich by task with finite group correction.
 df=d.dropna(subset=[y,x]+base)
 n=len(df);u,ix=np.unique(df.uid,return_inverse=True);m=len(u)
 if m<16 or df[x].std()<1e-10 or df[y].nunique()<2:return
 t=df[y].to_numpy(float);z=df[x].to_numpy(float)
 sd=z.std();z=(z-z.mean())/sd
 c=np.column_stack([np.ones(n),df[base].to_numpy(float)])
 M=np.column_stack([c,z])
 rank=np.linalg.matrix_rank(M)
 if rank>=n-2 or np.linalg.matrix_rank(c)==rank:return
 # Cluster-robust CR1. For pooled tests equalize total weight per problem.
 w=1/np.bincount(ix)[ix]
 v=M*np.sqrt(w[:,None])
 beta=np.linalg.lstsq(v,t*np.sqrt(w),rcond=None)[0];res=t-M@beta
 scores=(np.linalg.pinv(v)[-1]*np.sqrt(w))*res
 se=np.sqrt(np.square(np.bincount(ix,weights=scores)).sum()*m/(m-1)*(n-1)/(n-rank))
 if se<1e-12:return
 b=beta[-1];ci=stats.t.ppf(.975,m-1)*se
 p=stats.t.sf(abs(b/se),m-1)*2
 if y in ['fix','harm','changed','sign'] and min(sum(t==1),sum(t==0))<8:p=np.nan
 return dict(**extra,endpoint=y,feature=x,n=n,tasks=m,sd=sd,positive=sum(t>0),negative=sum(t<0),
      pp=100*b,lo=100*(b-ci),hi=100*(b+ci),p=p)
features={'A':['unc','all_unc','low'],'B':['revision','write_change','trend','changed_pass'],
 'C':['passes32'],'D':['gate_rate','gate_max','prior_share','burst','peak','close','spread'],
 'E':['avg8','avg17','avg26','avg35','hs_gap','drift8','drift17','drift26','drift35','hs_motion']}
primary=['unc','revision','passes32','gate_rate','hs_gap']
tests=[];des=[];fstats=[]
def analysis(d,scope,arms,ys,base,window=0):
 for m in ['both','Q','K']:
    t=d if m=='both' else d[d['mode']==m]
    for arm,fields in arms.items():
     for x in fields:
        if scope=='main':
            for result,g in t.dropna(subset=x).groupby('result'):
                des.append(dict(mode=m,arm=arm,feature=x,result=result,n=len(g),mean=g[x].mean(),median=g[x].median()))
        for y in ys:
            r=est(t,y,x,base+(['q'] if m=='both' else []),dict(scope=scope,mode=m,arm=arm,window=window))
            if r:tests.append(r)
s=subsets(a);x=s['summary']
analysis(x,'main',features,['delta','fix','harm','sign','changed'],controls+local)
for k,z in [('strict',s['strict']),('no_math',x[x.bench!='math']),('difficulty',x),('native',s['native'])]:
 analysis(z,k,features,['delta','fix','harm'],controls+local+(['bf_proxy'] if k=='difficulty' else []))
windows=pd.read_csv('windows.csv.gz')
for win in [4,16,64]:
 w=windows[(windows.window==win)&windows.consistent]
 fields=['unc','revision','slow','burst','close','peak','all_unc','write_change']
 z=x.drop(columns=fields).merge(w[['key']+fields],on='key')
 analysis(z,'rolling',{'A':fields[:1]+['all_unc'],'B':['revision','write_change'],'C':['slow'],'D':['burst','close','peak']},['delta','fix','harm'],controls+local,win)
save(des,'by_outcome.csv')
T=pd.DataFrame(tests)
T['family']=np.where((T.scope=='main')&T.feature.isin(primary)&(T.endpoint=='delta')&(T['mode']=='both'),'primary5','exploratory')
T['holm']=T.groupby('family').p.transform(holm)
save(T,'associations.csv')
print(T[T.family=='primary5'][['feature','n','tasks','pp','lo','hi','p','holm']].round(4).to_string(index=False))
print(T[T.family!='primary5'].nsmallest(6,'p')[['scope','mode','endpoint','feature','pp','p','holm']].to_string(index=False))
# Same task, both quantizers reached first edit. Compare both baseline effect and within-task gaps.
for name,d in [('clean',a[a.clean]),('both_edit',x),('raw',s['raw']),('strict',s['strict']),('no_math',x[x.bench!='math'])]:
 q=d[d['mode']=='Q'].set_index('uid');k=d[d['mode']=='K'].set_index('uid')
 ids=q.index.intersection(k.index)
 q=q.loc[ids];k=k.loc[ids];g=q.delta-k.delta
 res=pd.DataFrame({'uid':ids,'delta_Q':q.delta.values,'delta_K':k.delta.values,'delta_gap':g.values})
 for f in controls+local+list(set(primary+full)):
    res[f]=(q[f]-k[f]).values
    if f in ds:res[f]=q[f].values
 save(res,'pairs_'+name+'.csv')
 for var in ['delta_Q','delta_K','delta_gap']+primary+['peak','write_change']:
    w=res[var].dropna().to_numpy();n=len(w)
    if n<12:continue
    sim=rng.choice(w,(5000,n)).mean(1)
    lo,hi=np.quantile(sim,[.025,.975])
    v=w[w!=0];obs=abs(v.sum());hit=0
    for _ in range(50):hit+=sum(np.abs((rng.integers(0,2,(1000,len(v)),dtype='i1')*2-1)@v)>=obs-1e-9)
    fstats.append(dict(scope=name,kind='mean',feature=var,tasks=n,mean=w.mean(),lo=lo,hi=hi,p=(1+hit)/50001))
 if name!='clean':
    for f in sorted(set(primary+full)):
        r=est(res,'delta_gap',f,controls+local,dict(scope=name,kind='slope'))
        if r:fstats.append(r)
F=pd.DataFrame(fstats);F['holm']=holm(F.p);save(F,'paired.csv')
print(F[(F.scope=='both_edit')&(F.kind=='mean')][['feature','tasks','mean','lo','hi','p','holm']].round(5).to_string(index=False))
print(F[F.kind=='slope'].nsmallest(3,'p')[['scope','feature','pp','p','holm']])
# Descriptive classification changes, exact paired baseline on independent task rows.
out=[]
for k,d in [('clean',a[a.clean]),*s.items()]:
 for (m,b),z in pd.concat([d,d.assign(bench='all')]).groupby(['mode','bench']):
    pos=sum(z.delta==1);neg=sum(z.delta==-1)
    out.append(dict(scope=k,mode=m,bench=b,n=len(z),native=z.native.sum(),h17=z.h17.sum(),fixed=pos,spoiled=neg,
         pp=z.delta.mean()*100,p=stats.binomtest(pos,pos+neg).pvalue if pos+neg else 1))
O=pd.DataFrame(out);O['holm']=holm(O.p);save(O,'outcomes.csv')
