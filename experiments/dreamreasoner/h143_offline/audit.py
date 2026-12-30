"""Task-balanced associations with transfer risk. Conditional on OOF predictions."""
from prepare import *
from scipy.stats import t as student, fisher_exact
rng=np.random.default_rng(14301)
def holm(t):
 t['holm']=np.nan
 for fam,g in t.groupby('family'):
  s=g.p.fillna(1).sort_values()
  t.loc[s.index,'holm']=(s*np.arange(len(s),0,-1)).cummax().clip(upper=1)
 t.loc[t.p.isna(),'holm']=np.nan
 return t
def frame():return pd.read_csv('branches.csv.gz',low_memory=False)
def cohorts(f):
 g=f[f.main143 & f.graded].copy()
 yield 'primary',g
 for name,keep in [('exact',g.exact==1),('isolated',g.strict),('no_follow',g.no_follow),('historical',g.source=='historical'),('no_review',g.review==0),('top_two',g.det_pair.eq(True)),('unambiguous',~g.issue),('aime',g.domain=='aime'),('outside_aime',g.domain!='aime'),('nonmerge_observed',g['merge']==0),('merge_observed',g['merge']==1)]:
  yield name,g[keep]
 common=g.groupby(['uid','kind'])['mode'].transform('nunique')==2
 yield 'shared_tasks',g[common]
 yield 'first_per_task',g.sort_values(['bl','step','id']).drop_duplicates(['uid','mode','kind'])
 a=f[f.eligible&f.graded]
 yield 'graded_fallback',a[a.available_pick&a.leader]
 yield 'all_B',a[a.leader]
 yield 'all_orders',a
 yield 'all_picked',a[a.pick]
 yield 'all_scored',f[f.graded]
 h=a[a.pick&a.ref.isin(['A','B'])].copy()
 rev=h.ref.eq('A')
 h.loc[rev,['goldA','goldB']]=h.loc[rev,['goldB','goldA']].values
 h['delta']=h.reverse
 h['fix']=h.delta.where(h.goldA==0);h['harm']=(-h.delta).where(h.goldA==1);h['sign']=(h.delta>0).astype(float).where(h.flip==1)
 yield 'orient_to_BF',h
def counts(z,attrs):
 n=len(z);d=z.delta;pos=int((d==1).sum());neg=int((d==-1).sum())
 return dict(**attrs,n=n,tasks=z.uid.nunique(),states=z.state.nunique(),wrong=int((z.goldA==0).sum()),right=int((z.goldA==1).sum()),
  fixed=pos,spoiled=neg,same_right=int(((z.goldA==1)&(d==0)).sum()),same_wrong=int(((z.goldA==0)&(d==0)).sum()),
  net=pos-neg,net_rate=d.mean(),fix_rate=z.fix.mean(),harm_rate=z.harm.mean(),task_net=z.groupby('uid').delta.mean().mean(),
  task_fix=z.groupby('uid').fix.mean().mean(),task_harm=z.groupby('uid').harm.mean().mean(),risk=z.risk.mean(),merged=z['merge'].mean(),final=z.final.mean())
def estimate(z,x,y,attr,matched=False,repeat=0):
 v=z.loc[z[y].notna()].copy()
 if not len(v):return None
 a=v[x].to_numpy(float);b=v[y].to_numpy(float)
 u,ids=pd.factorize(v.uid);n=len(ids)
 def by(s):return np.bincount(u,s,minlength=n)
 w=v.per_state.values if attr['scope'] in ['all_B','all_orders','all_scored'] else np.ones(len(a))
 w=w/by(w)[u]
 if matched:
  a=a-by(w*a)[u];b=b-by(w*b)[u]
  ok=by(w*a*a)>1e-12
 else:ok=np.ones(n,bool)
 n=int(ok.sum())
 if not n:return None
 B=np.array([by(w*i)[ok] for i in [a,b,a*a,a*b]]).T
 def slope(B):
  xx,yy,x2,xy=B.T;var=x2-xx*xx
  return np.divide(xy-xx*yy,var,out=np.full_like(var,np.nan),where=var>1e-12)
 scale=.25 if x!='high' else 1.
 est=float(slope(B.mean(0)))*scale
 if not np.isfinite(est):return None
 out=dict(**attr,metric=y,score=x,within=matched,tasks=n,n=int(ok[u].sum()),estimate=est)
 if y!='delta':
  wt=v.loc[ok[u]]
  out.update(events=int(wt[y].sum()),event_tasks=wt.loc[wt[y]==1,'uid'].nunique(),nonevent_tasks=wt.loc[wt[y]==0,'uid'].nunique())
  if not matched:
   i=np.argsort(a);o=np.r_[0,np.cumsum(a[i][1:]!=a[i][:-1])]
   rank=np.empty_like(o);rank[i]=o
   pos=b*w;neg=(1-b)*w
   r=np.bincount(rank,neg)
   if pos.sum()*neg.sum()>0:out['auc']=pos@((np.cumsum(r)-r*.5)[rank])/(pos.sum()*neg.sum())
 if not repeat:return out
 out['p']=np.nan
 if n<10 or (y!='delta' and min(out['event_tasks'],out['nonevent_tasks'])<5):return out
 if y=='delta' and np.sum(np.abs(B[:,1])+np.abs(B[:,3])>1e-12)<5:return out
 if x=='high' and not matched and min((B[:,0]>0).sum(),(B[:,0]<1).sum())<5:return out
 # A zero outcome cell gives a spurious zero variance in an arm of the Wald contrast.
 # Keep the point estimate, use the separate Fisher sensitivity for sparse tables.
 if x=='high' and not matched and y!='delta' and len(set(zip(a,b)))<4:return out
 xx,yy=B.mean(0)[:2]
 den=B[:,2]-2*xx*B[:,0]+xx**2
 vec=(B[:,3]-xx*B[:,1]-yy*B[:,0]+xx*yy-est/scale*den)/den.sum()*scale
 se=np.sqrt(n/(n-1)*sum(vec**2))
 if se<1.e-12:return out
 p=2*student.sf(abs(est/se),n-1)
 vals=[]
 for _ in range(repeat//500):
  vals.extend(slope(B[rng.integers(n,size=(500,n))].mean(1))*scale)
 lo,hi=np.nanquantile(vals,[.025,.975])
 out.update(lo=lo,hi=hi,se=se,p=p)
 return out
def run():
 f=frame()
 records=[];rows=[];details=[];sparse=[]
 for name,g in cohorts(f):
  for (m,k),z in g.groupby(['mode','kind']):
   attr=dict(scope=name,mode=m,kind=k)
   for band,w in [('total',z),('rest',z[~z.high]),*list(z.groupby('band'))]:
    if len(w):records.append(counts(w,dict(**attr,band=band)))
   if k=='unknown':continue
   for y in ['fix','harm','delta','flip','sign']:
    for x in ['risk','high']:
     for within in ([False,True] if name=='primary' else [False]):
      family='main' if name=='primary' and y in ('delta','fix','harm') and x=='risk' and not within else name+'_'+x+('_within' if within else '_extra')
      row=estimate(z,x,y,dict(**attr,family=family),within,10000 if name=='primary' else 2000 if name in ['isolated','exact','graded_fallback','all_B','all_picked','shared_tasks','orient_to_BF','all_scored','all_orders'] else 0)
      if row:rows.append(row)
    if name!='primary':continue
    for sc in ['within','pooled','seed_14201','seed_14202','seed_14203','minp','merge','final']:
     v=z.assign(aux=1-z[sc].astype(float))
     r=estimate(v,'aux',y,dict(**attr,family=sc))
     if r:details.append(r)
    if y not in ['fix','harm','sign','flip']:continue
    v=z.dropna(subset=[y]).sort_values(['bl','step','id']).drop_duplicates('uid')
    a=pd.crosstab(v.high.astype(int),v[y].astype(int)).reindex(index=[0,1],columns=[0,1],fill_value=0)
    sparse.append(dict(**attr,metric=y,family='one_per_uid',tasks=len(v),high_1=a.at[1,1],high_0=a.at[1,0],rest_1=a.at[0,1],rest_0=a.at[0,0],p=fisher_exact(a.values).pvalue))
  print(name,len(g),flush=True)
 res=holm(pd.DataFrame(rows))
 save(res,'associations.csv');save(records,'strata.csv');save(details,'other_scores.csv');save(holm(pd.DataFrame(sparse)),'one_per_task.csv')
 cols=['mode','kind','metric','n','tasks','estimate','lo','hi','auc','p','holm']
 t=res.query("family=='main'")[cols]
 save(t,'primary.csv')
 print(t.round(5).to_string(index=False))
if __name__=='__main__':run()
