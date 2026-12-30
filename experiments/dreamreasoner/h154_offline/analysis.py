from fit import get
from scan import *
from scipy.stats import rankdata,norm
from collections import Counter
def holm(p):
 x=p.fillna(1).to_numpy();i=x.argsort()
 return pd.Series(np.minimum(1,np.maximum.accumulate(x[i]*np.arange(len(x),0,-1)))[np.argsort(i)],index=p.index).where(p.notna())
def test(d,v):
 v=np.asarray(v,float);ok=np.isfinite(v)
 if not ok.any():return {}
 a=pd.DataFrame(dict(uid=d.uid.values[ok],v=v[ok])).groupby('uid').v.agg(['size','sum'])
 n,x=a.to_numpy().T; cnt=Counter({0:1})
 for val in x[x!=0].astype(int):
  z=Counter()
  for k,w in cnt.items():z[k+val]+=w;z[k-val]+=w
  cnt=z
 p=sum(w for k,w in cnt.items() if abs(k)>=abs(x.sum()))/sum(cnt.values())
 rng=np.random.default_rng(15401)
 ix=rng.integers(len(n),size=(5000,len(n)))
 lo,hi=np.percentile(x[ix].sum(1)/n[ix].sum(1)*100,[2.5,97.5])
 return dict(n=int(n.sum()),tasks=len(n),active=int((x!=0).sum()),net=int(x.sum()),pp=100*x.sum()/n.sum(),lo=lo,hi=hi,p=p)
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
def slices(d,pair):
 if pair:
  yield 'all841',d
  d=d[d.conflict]
  for k,f in [('strict',d.strict),('no_follow',d.no_follow),('top_two',d.top_two),('end_digit',(d.R>=24)&(d.Rdigit==1)),('last4',d.R>=28),('other',d.R<24)]:yield k,d[f==1]
 else:
  yield 'all_states',d
  for s,a in d.groupby('src'):yield str(s),a
  d=d[d.kind!='Same']
 yield 'conflict',d
 for q,g in [('pooled',d),*d.groupby('mode')]:
  if q!='pooled':yield q,g
  for k,a in g.groupby('kind'):yield q+'_'+k,a
  z=g[g.R>=24];yield q+'_end',z
  for k,a in z.groupby('kind'):yield q+'_end_'+k,a
def run():
 s=get('paired_scored.csv.gz');v=get('single_scored.csv.gz')
 models=[k[:-10] for k in s if k.endswith('_changed_L')]
 assert 'transfer_basic' in models
 direction=[];effects=[];overview=[];risk=[]
 for paired,data in [(False,v),(True,s)]:
  for group,d in slices(data,paired):
   if not len(d):continue
   if paired:
    y=d.left_gain
    overview.append(dict(group=group,n=len(d),tasks=d.uid.nunique(),Lonly=sum(d.signed==1),Ronly=sum(d.signed==-1),both=sum((d.Rflip+d.Lflip)==2),neither=sum((d.Rflip+d.Lflip)==0),graded=y.count(),Lwin=sum(y==1),Rwin=sum(y==-1),tie=sum(y==0)))
   for target in ['changed','early']:
    if paired:
     signed=(d.signed if target=='changed' else d.signed1).to_numpy()
     mask=signed!=0
     yy=signed[mask]>0
     y=np.r_[d.Lflip,d.Rflip] if target=='changed' else np.r_[d.Learly,d.Rearly]
     g=pd.factorize(np.tile(d.uid,2))[0];gd=pd.factorize(d.uid[mask])[0]
     def rank(m):
      if m=='left':return np.ones(len(d))
      if m=='native':return np.where(d.L==d.A,1.,-1.)
      if m=='confidence':return (d.ptL-d.ptR).to_numpy()
      return (d[m+'_'+target+'_L']-d[m+'_'+target+'_R']).to_numpy()
     basic=rank('transfer_basic')
     ba,bh=auc(yy,basic[mask])
     for model in ['left','native','confidence']+models:
      r=rank(model);l=(r>=0).astype(int);a,h=auc(yy,r[mask])
      direction.append(dict(group=group,target=target,model=model,n=sum(mask),tasks=d.uid[mask].nunique(),left=sum(yy),correct=sum(l[mask]==yy),chooseL=l.sum(),auc=a,**contrast(gd,a-ba,h-bh)))
      for ref in ['left','native','transfer_basic']:
       f=l-(rank(ref)>=0).astype(int)
       for outcome,value in [('preservation',signed),('grade',d.left_gain)]:
        effects.append(dict(group=group,target=target,model=model,ref=ref,outcome=outcome,**test(d,f*value)))
    else:
     y=d[target].values;g=pd.factorize(d.uid)[0]
    for model in models:
     k=model+'_'+target
     if not paired and k not in d:continue
     x=np.r_[d[k+'_L'],d[k+'_R']] if paired else d[k].values
     a,h=auc(y,x)
     if model=='transfer_basic':base,inf=a,h
     risk.append(dict(sample='both' if paired else 'single',group=group,target=target,model=model,n=len(y),events=y.sum(),tasks=d.uid.nunique(),auc=a,**contrast(g,a-base,h-inf)))
 for rows,file in [(direction,'direction'),(effects,'effects'),(risk,'risk')]:
  a=pd.DataFrame(rows)
  by=['target']+(['sample'] if file=='risk' else ['ref','outcome'] if file=='effects' else [])
  a['holm']=a.groupby(by).p.transform(holm)
  save(a,file+'.csv')
 save(overview,'counts.csv')
 c=get(src(153,'controls.csv'))
 z=c.merge(s[['state','L','R','id','left','right','visible']+[x for x in s if '_changed_' in x]],on='state',suffixes=('_control','_pair'))
 assert (z.groupby('state').size()==2).all() and (z.effect==z.natural_ok-z.forced_ok).all()
 z['cost']=z.forced_ok-z.natural_ok
 for model in models:
  z[model+'_protect']=(z[model+'_changed_L']>=z[model+'_changed_R'])==(z.pos==z.L)
 save(z,'controls.csv')
 a=z[z.conflict==1];out=[]
 for mod in ['left']+models:
  use=a.pos==a.L if mod=='left' else a[mod+'_protect']
  out.append(dict(model=mod,**test(a[use],a.cost[use].to_numpy()-a.cost[~use].to_numpy()),harm=sum(a.cost[use]>0),benefit=sum(a.cost[use]<0)))
 o=pd.DataFrame(out);o['holm']=holm(o.p);save(o,'control_test.csv')
 print('Done',len(direction),len(effects),len(risk))
if __name__=='__main__':run()
