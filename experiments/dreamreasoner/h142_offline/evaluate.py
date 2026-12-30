"""Task-balanced AUC; paired, task-clustered inference conditional on predictions."""
from fit import *
from scipy.stats import t as student
from scipy.special import stdtr
keys=['A','B','C','D','E','F']
def rates(y,x,w):
 i=np.argsort(x);z=x[i]
 u=np.r_[0,np.cumsum(z[1:]!=z[:-1])]
 ix=np.empty_like(u);ix[i]=u
 pos=w*y;neg=w*(1-y)
 def lower(w):
  h=np.bincount(ix,w)
  return (h.cumsum()-.5*h)[ix]/w.sum()
 a=lower(neg);b=1-lower(pos)
 f=(a@pos)/pos.sum()
 infl=pos*(a-f)/pos.sum()+neg*(b-f)/neg.sum()
 return f,infl
def pval(mu,vec):
 se=np.sqrt(len(vec)/(len(vec)-1)*(vec@vec))
 if se<1.e-12:return np.nan if abs(mu)>1e-10 else 1.
 return 2*stdtr(len(vec)-1,-abs(mu/se))
def boot(y,x,w,u,samp):
 # Aggregate the weighted concordance kernel once. Rows and columns correspond to tasks.
 a=np.flatnonzero(y==1);b=np.flatnonzero(y==0)
 d=x[a,None]-x[b]
 z=(np.sign(d)+1)*.5*w[a,None]*w[b]
 n=samp.shape[1]
 h=np.bincount((u[a,None]*n+u[b]).ravel(),z.ravel(),minlength=n*n).reshape(n,n)
 den=(samp@np.bincount(u,y*w,minlength=n))*(samp@np.bincount(u,(1-y)*w,minlength=n))
 return np.divide(((samp@h)*samp).sum(1),den,out=np.full(len(samp),np.nan),where=den>0)
def holm(g):
 g['holm']=np.nan
 for fam,b in g.dropna(subset=['p']).groupby('family'):
  s=b.p.sort_values()
  g.loc[s.index,'holm']=(s*np.arange(len(s),0,-1)).cummax().clip(upper=1)
 return g
def scoring():
 rng=np.random.default_rng(14204)
 t=pd.read_csv('states.csv').rename(columns={'A':'pos_A','B':'pos_B'})
 s=pd.read_csv('scores.csv.gz',low_memory=False)
 scores=s.groupby(['idx','target','route','subset'],as_index=False)[['prior']+keys].mean().merge(t,on='idx',validate='m:1')
 scores.to_csv('averages.csv.gz',index=False,float_format='%.12g')
 br=pd.read_csv('branches.csv.gz').rename(columns={'A':'pos_A','B':'pos_B'})
 raw=br.merge(scores[['idx','target','route','subset','prior']+keys],on='idx')
 raw.to_csv('all_branches_scored.csv.gz',index=False,float_format='%.12g')
 rows=[];tests=[];bands=[];aux=[];tasks=[]
 for (sub,goal,route,m,k),q in scores.groupby(['subset','target','route','mode','kind']):
  if k=='unknown':continue
  if goal!='final':q=q[q.masks>2]
  scopes={'main':q}
  if sub=='all':
   scopes.update(leader=q[q.leader],isolated=q[q.isolated],top_two=q[q.top_two],hidden=q[q.hidden],exact=q[q.exact==1],without_tiny=q[q.masks>=6],unambiguous=q[~(q.ambiguous|q.amb_final)],aime=q[q.domain=='aime'],other=q[q.domain!='aime'])
  for scope,g in scopes.items():
   y=g[goal].to_numpy(float)
   u,ids=pd.factorize(g.uid)
   n=len(ids)
   if n<2 or len(set(y))!=2:continue
   w=1/np.bincount(u)[u]
   args=dict(subset=sub,target=goal,route=route,mode=m,kind=k,scope=scope,n=len(g),tasks=n,positive=int(y.sum()),rate=w@y/n)
   rich=(scope=='main' or (scope in ['isolated','leader','top_two'] and goal=='merge' and route=='cross'))
   pred={}
   if rich:samp=rng.multinomial(n,np.full(n,1/n),size=3000).astype(float)
   for key in keys:
    if scope!='main' and key not in ['C','A','D']:continue
    x=g[key].values
    if not np.isfinite(x).all():continue
    a,inf=rates(y,x,w);vec=np.bincount(u,inf)
    rec=dict(**args,model=key,auc=a,auc_raw=rates(y,x,np.ones(len(y)))[0],
       brier=w@((x-y)**2)/n if key!='A' else None,prior_brier=w@((g.prior.values-y)**2)/n)
    if rich:
     b=boot(y,x,w,u,samp)
     rec['lo'],rec['hi']=np.nanquantile(b,[.025,.975])
     pred[key]=(a,vec,b)
    if scope=='main' and sub=='all' and key=='C' and goal=='merge':
     for name,cut in [('low',x<.35),('middle',(x>=.35)&(x<.65)),('high',x>=.65)]:
      if cut.any():
       v=g[cut];z=v[v.leader].delta.dropna()
       bands.append({**args,'band':name,'rows_band':len(v),'tasks_band':v.uid.nunique(),'prob':x[cut].mean(),'merged':int(y[cut].sum()),'fraction':y[cut].mean(),'final_rate':v.final.mean(),'graded_leader':len(z),'wins':int((z==1).sum()),'losses':int((z==-1).sum())})
     wt=[]
     for j in np.unique(u):
      h=u==j
      if np.unique(y[h]).size==2:
       within=rates(y[h],x[h],np.ones(h.sum()))[0];wt.append(within)
       tasks.append(dict(route=route,mode=m,kind=k,uid=ids[j],n=int(h.sum()),auc=within))
     rec['within_tasks']=len(wt);rec['within_auc']=np.mean(wt) if wt else np.nan
    rows.append(rec)
   if rich:
    for key,base in [('C','chance'),('C','A'),('C','B'),('D','C'),('E','C'),('F','C')]:
     if key not in pred or (base!='chance' and base not in pred):continue
     if scope!='main' and (key!='C' or base!='chance'):continue
     if sub in ['Pure','Mixed'] and base!='chance':continue
     a,inf,b=pred[key]
     a0,i0,b0=pred[base] if base!='chance' else (.5,0,.5)
     lo,hi=np.nanquantile(b-b0,[.025,.975])
     if sub=='all' and scope=='main' and goal=='merge' and route=='cross':
      family='primary' if base=='chance' else 'added_features'
     elif sub=='hidden' and goal=='merge' and route=='cross':family='hidden_transfer'
     else:family='secondary_'+sub+'_'+goal
     tests.append(dict(**args,model=key,base=base,auc=a,delta=a-a0,lo=lo,hi=hi,p=pval(a-a0,inf-i0) if n>=15 and min(y.sum(),len(y)-y.sum())>=5 else np.nan,family=family))
 print('evaluated',len(rows),flush=True)
 for (seed,sub,goal,rt,m,k),g in s.groupby(['seed','subset','target','route','mode','kind']):
  if k=='unknown':continue
  if goal!='final':g=g[t.masks.values[g.idx.values]>2]
  y=g.y.values;u,v=pd.factorize(g.uid)
  if len(set(y))<2:continue
  w=1/np.bincount(u)[u]
  for key in keys:
   if g[key].notna().all():
    aux.append(dict(seed=seed,subset=sub,target=goal,route=rt,mode=m,kind=k,model=key,auc=rates(y,g[key].values,w)[0]))
 for name,l in [('seed_metrics',aux),('bands',bands),('within_tasks',tasks),('metrics',rows),('tests',holm(pd.DataFrame(tests)))]:
  pd.DataFrame(l).to_csv(name+'.csv',index=False,float_format='%.10g')
 a=pd.DataFrame(rows)
 main=a.query("scope=='main' and subset=='all' and target=='merge' and model=='C'")
 main.to_csv('primary.csv',index=False)
 print(main[['route','mode','kind','n','tasks','auc','lo','hi','within_auc','within_tasks']].round(4).to_string(index=False))
if __name__=='__main__':scoring()
