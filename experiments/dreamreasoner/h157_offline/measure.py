from common import *
from scipy.stats import rankdata,norm
from functools import lru_cache
def adjust(a,family):
 def holm(p):
  x=p.fillna(1).to_numpy();i=x.argsort()
  return pd.Series(np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)))[np.argsort(i)],index=p.index).where(p.notna())
 a['holm']=a.groupby(family).p.transform(holm)
 return a
def auc(y,x):
 y=np.asarray(y,bool);x=np.asarray(x);a=y.sum();b=len(y)-a
 if min(a,b)<1:return np.nan,np.zeros(len(y))
 r=rankdata(x)
 s=(r[y]-rankdata(x[y]))/b;t=1-(r[~y]-rankdata(x[~y]))/a
 v=np.empty(len(y));v[y]=(s-s.mean())/a;v[~y]=(t-t.mean())/b
 return s.mean(),v
def contrast(g,delta,h):
 x=np.bincount(g,weights=h);n=len(x)
 if n<2 or not np.isfinite(delta):return {}
 se=np.linalg.norm(x)*np.sqrt(n/(n-1))
 return dict(delta=delta,lo=delta-1.96*se,hi=delta+1.96*se,p=2*norm.sf(abs(delta)/se) if se>1e-12 else 1)
@lru_cache(maxsize=5000)
def exact(v):
 cnt=Counter({0:1})
 for val in v:
  z=Counter()
  for k,w in cnt.items():z[k+val]+=w;z[k-val]+=w
  cnt=z
 return sum(w for k,w in cnt.items() if abs(k)>=abs(sum(v)))/sum(cnt.values())
def sign(ids,y):
 y=np.asarray(y);mask=np.isfinite(y);y=y[mask]
 if not len(y):return dict(n=0)
 g,_=pd.factorize(np.asarray(ids)[mask])
 x=np.bincount(g,weights=y)
 assert np.all(x==x.astype(int))
 return dict(n=len(y),tasks=len(x),active=int((x!=0).sum()),plus=int((y>0).sum()),minus=int((y<0).sum()),net=int(y.sum()),p=exact(tuple(sorted(x[x!=0].astype(int).tolist()))))
def groups(d):
 yield 'all',d
 for k in ['Pure','Mixed']:yield k,d[d.kind==k]
def slices(d):
 for a,g in groups(d):
  yield a,g
  for col in ['mode','domain']:
   for q,u in g.groupby(col):yield a+'_'+q,u
  for key,mask in [('strict',g.strict),('nondigit',g.nondigit)]:
   yield a+'_'+key,g[mask]
def describe(d):
 rows=[];stats=[];flow=[]
 for name,t in slices(d):
  for key,u in [('all',t),*t.groupby('pair_type')]:
   g=u.clean_gain.dropna()
   rows.append(dict(group=name,grouping=key,n=len(u),tasks=u.uid.nunique(),change_L=u.Learly.sum(),change_R=u.Rearly.sum(),both=(u.change==2).sum(),asym=u.dir1.abs().sum(),asym_write=u.dirW.abs().sum(),both_write=(u.Lflip*u.Rflip).sum(),left_gain=(g>0).sum(),right_gain=(g<0).sum(),graded=len(g),strict_graded=u.strict_gain.count(),strict_diff=u.strict_gain.abs().sum(),div0=u.div0.sum(),marker=u.sig0.sum(),div1=u.div1.sum(),waitL_winner=(u.Ldp>u.Rdp).sum(),dpL=u.Ldp.mean(),dpR=u.Rdp.mean(),Lstable=u.Lstable_dp.mean(),Rstable=u.Rstable_dp.mean(),Lstable_n=u.Lstable_dp.count(),Rstable_n=u.Rstable_dp.count(),otherL=u.Lother.mean(),otherR=u.Rother.mean()))
  for k,y in [('left_first',t.clean_gain),('vulnerable_first',t.clean_gain*t.dir1.where(t.dir1!=0)),('influencer_first',t.clean_gain*t.other_dir.where(t.other_dir!=0)),('early_side',t.dir1),('retained_direction',t.dirW*t.dir1.where(t.dir1!=0)),('more_changes',t.other_dir),('top_conf_gain',np.sign(t.Ldp-t.Rdp))]:
   stats.append(dict(group=name,test=k,**sign(t.uid,y)))
  for k,g in [('all',t),*t.groupby('pair_type'),*t.groupby('content')]:
   for step in [0,1,2,3,4,8]:
    x=g['div'+str(step)]
    flow.append(dict(group=name,category=k,block=step,n=x.count(),different=x.sum(),fraction=x.mean(),distance=g['dist'+str(step)].mean(),graded=g.clean_gain.count(),answer_diff=g.answer_diff.sum()))
 save(rows,'counts.csv');save(flow,'flow.csv');save(adjust(pd.DataFrame(stats),'test'),'directions.csv')
def score(d):
 p=get('predictions.csv.gz')
 p['scheme']=p.route.str.split('_').str[0]
 rows=[];actions=[]
 for route,g in list(p.groupby('route'))+list(p.groupby('scheme')):
  if route=='pooled' and len(rows) and any(x['route']=='pooled' for x in rows):continue
  table={m:t.set_index('id').sort_index() for m,t in g.groupby('model')}
  ids=table['base'].index
  assert ids.is_unique and all(t.index.equals(ids) for t in table.values())
  df=d.set_index('id').loc[ids].reset_index()
  for name,z in groups(df):
   if len(z)==0:continue
   j=z.index.to_numpy();uid=z.uid.to_numpy();n=len(z);task=pd.factorize(uid)[0]
   inputs={m:t[['Learly','Rearly','Lwrite','Rwrite','Ldp','Rdp']].values[j] for m,t in table.items()}
   inputs['confidence']=np.tile(1-z[['ptL','ptR']].values,(1,3))
   for k,label in enumerate(['early','write','dp']):
    y=z[['L'+('flip' if label=='write' else label),'R'+('flip' if label=='write' else label)]].values
    dy=np.sign(y[:,0]-y[:,1]);mask=dy!=0
    base=inputs['base'][:,2*k:2*k+2]
    targets={'side':(dy[mask]>0,uid[mask],lambda a:(a[:,0]-a[:,1])[mask])}
    if label!='dp':
     targets['risk']=(y.ravel().astype(bool),np.repeat(uid,2),lambda a:a.ravel())
     targets['any']=(y.any(1),uid,lambda a:a.mean(1))
    for what,(truth,ids0,fun) in targets.items():
     codes,unique=pd.factorize(ids0);a0,h0=auc(truth,fun(base))
     for model,mat in inputs.items():
      x=mat[:,2*k:2*k+2];q=fun(x);a,h=auc(truth,q)
      out=dict(route=route,group=name,label=label,test=what,model=model,n=len(truth),tasks=len(unique),pos=truth.sum(),neg=len(truth)-truth.sum(),auc=a,base=a0)
      if min(out['pos'],out['neg'])>=5 and len(unique)>=10:
       out.update(contrast(codes,a-a0,h-h0))
      if what=='side':
       val=(2*truth.astype(int)-1)*np.sign(q)
       out.update(correct=(val>0).sum(),ties=(val==0).sum(),accuracy=(val.mean()+1)/2 if len(val) else np.nan)
       if len(val) and len(unique)>=5:out['side_p']=sign(ids0,val)['p']
      if label=='dp':out['mae']=np.abs(y-x).mean()
      rows.append(out)
    if label!='dp':
     for model,mat in inputs.items():
      direction=np.sign(mat[:,2*k]-mat[:,2*k+1])
      for typ,obs in [('reviewed',z.clean_gain),('strict',z.strict_gain)]:
       gains=direction*obs.to_numpy()
       actions.append(dict(route=route,group=name,label=label,model=model,subset=typ,**sign(uid,gains)))
 f=pd.DataFrame(rows)
 adjust(f,['route','label','test'])
 # sign tests of accuracy over 50%, separate from AUC difference vs base
 sub=f[f.test=='side'].copy();sub['p']=sub.side_p
 f['side_holm']=adjust(sub,['route','label']).holm
 save(f,'metrics.csv')
 save(adjust(pd.DataFrame(actions),['route','label','subset']),'policies.csv')
if __name__=='__main__':
 d=get('pairs.csv.gz');describe(d);score(d)
 print('OK')
