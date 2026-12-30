from stats import *
p=get('predictions.csv.gz')
def slices(s):
 yield 'all',s
 for k in ['Pure','Mixed']:yield k,s[s.kind==k]
 for name in ['last','four','all','strict','top_two']:yield 'recorded_'+name,s[s[name]]
 yield 'same_trace',s[s.source!='aligned']
 for t in ['K','Q']:yield t,s[s['mode']==t]
def summary():
 scores=[];effects=[];tops=[]
 for (label,route),t in p.groupby(['label','route']):
  for key,s in slices(t):
   if len(s)==0:continue
   v=s.y.to_numpy(bool);g,tasks=pd.factorize(s.uid)
   stats={}
   for model in p.columns[p.columns.get_loc('weak'):]:
    a,h=auc(v,s[model])
    stats[model]=a,h
    scores.append(dict(label=label,route=route,subset=key,n=len(s),tasks=len(tasks),positive=v.sum(),model=model,auc=a))
    if key=='all':
     ix=np.argsort(s[model].values,kind='stable')[::-1]
     for f in [.1,.2,.3]:
      j=ix[:round(len(ix)*f)]
      tops.append(dict(label=label,route=route,model=model,share=f,n=len(j),hit=v[j].sum(),precision=v[j].mean(),recall=v[j].sum()/v.sum(),select_cut=s[model].values[j[-1]]))
   if len(tasks)<10 or min(v.sum(),(~v).sum())<5:continue
   checks=[('conf_vectors','conf'),('current','conf'),('current','weak'),('joint_four','weak')]
   for w in ['last','four','all']:
    checks.extend([('joint_'+w,b) for b in ['current','conf','conf_'+w]])
   for m,b in checks:
    a,h=stats[m];a0,h0=stats[b]
    effects.append(dict(label=label,route=route,subset=key,method=m,ref=b,auc=a,auc0=a0,**contrast(g,a-a0,h-h0)))
 save(scores,'scores.csv');save(tops,'selection.csv')
 save(adjust(pd.DataFrame(effects),['label','route']),'effects.csv')
 # domain transfer and target-specific strata
 out=[]
 for (label,route,target),u in p.groupby(['label','route','target']):
  for name,z in [('all',u),*u.groupby('kind')]:
   for m in ['weak','conf','current','joint_last','joint_four','joint_all']:
    out.append(dict(label=label,route=route,target=target,group=name,n=len(z),tasks=z.uid.nunique(),pos=z.y.sum(),model=m,auc=auc(z.y,z[m])[0]))
 save(out,'transfer.csv')
summary()
d=get('cases.csv.gz')
z=d[d.answer_diff.notna()].copy()
results=[];counts=[];tests=[]
for name,frame in [('all',d),('strict',d[d.strict]),*d.groupby('kind'),*d.groupby('mode'),*[(k+'_'+v,t) for (k,v),t in d.groupby(['mode','kind'])]]:
 for out,t in frame.groupby('outcome'):
  counts.append(dict(subset=name,outcome=out,n=len(t),tasks=t.uid.nunique(),cap=(t.n_cap>0).sum(),loop=(t.n_period>0).sum(),same_box=t.same_box.sum(),two_boxes=(t.n_hasbox==2).sum(),strict=t.strict.sum(),later_free=t.no_follow.sum()))
 u=frame[frame.answer_diff.notna()]
 for key,v in [('all',u),('cap',u[u.n_cap>0]),('below_cap',u[u.n_cap==0])]:
  if len(v):tests.append(dict(subset=name,group=key,**sign(v.uid,v.goldB-v.goldA)))
 for ctrl in ['same','pass','fail']:
  a=u if ctrl=='same' else u[(u.answer_diff==1)|(u.outcome==ctrl)]
  for stage,cols in [('pre','bl masks step distance adjacent same gap pair_conf risk asym align cos8 cos17 cos26 cos35'),('early','peer_delta peak_gain post_conf Lother Rother'),('block','wait_max dist0 first_relative marker other_rate'),('later','jac128 jac512 dist1 dist4 jaccard_after length_ratio one_cap one_period')]:
   for col in cols.split():
    if col=='adjacent':col='adj'
    s=a[a[col].notna()];y=s.answer_diff.to_numpy(bool);x=s[col].values
    if not y.any() or y.all():continue
    g,ids=pd.factorize(s.uid);r,h=auc(y,x)
    e=contrast(g,r-.5,h) if min(y.sum(),(~y).sum())>=8 and min(s.uid[y].nunique(),s.uid[~y].nunique())>=6 else {}
    results.append(dict(subset=name,control=ctrl,stage=stage,feature=col,n1=y.sum(),n0=(~y).sum(),tasks=len(ids),mean1=x[y].mean(),mean0=x[~y].mean(),median1=np.median(x[y]),median0=np.median(x[~y]),auc=r,**e))
save(counts,'counts.csv');save(adjust(pd.DataFrame(tests),['group']),'direction.csv')
s=adjust(pd.DataFrame(results),['subset','control'])
save(s,'contrasts.csv')
print(s.query('subset=="all" and control=="same"').nsmallest(5,'p')[['feature','auc','p','holm']].to_string(index=False))
print(get('scores.csv').query('subset=="all"').pivot(index='model',columns=['label','route'],values='auc').round(3))
